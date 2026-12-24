// On A5, AIC and its two AIVs use the same page schedule. All AIVs,
// including those with no score tile, participate in the phase barriers.
#include "kernel_operator.h"
#if (__CCE_AICORE__ == 310)
#include "qlih_schedule.h"
#include "qli_v2_score_cube.h"
#include "qli_v2_score_vector.h"
#include "qli_v2_ld.h"
#include "qlih_plan.h"
#include "qlih_hot_keys.h"

namespace qlih {
template<typename T>
__aicore__ inline AscendC::GlobalTensor<T> GM(GM_ADDR ptr)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

__simt_vf__ __launch_bounds__(LANES) inline void Skip(
    __gm__ int *snap, __gm__ int *count, int mode)
{
    if (threadIdx.x < 8) L2Store(snap + threadIdx.x, threadIdx.x ? 0 : mode);
    if (!threadIdx.x) L2Store(count, 0);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void Invalidate(
    __gm__ int *src, __gm__ int *dst, __gm__ int *counts, int q)
{
    ClearQueries(src, dst, counts, q);
}

struct Inputs {
    __gm__ int *resident, *hot, *ends, *lengths, *first, *rows, *pool, *epochs;
    __gm__ int *state, *slots, *counts, *bits, *snap;
    __gm__ int *topSrc, *topDst, *topCounts, *copySrc, *copyDst, *copyCounts;
    __gm__ const int *reverse;
};

class Kernel {
public:
    Inputs x;
    QlihTilingData t;

    __aicore__ inline void Run(AscendC::TPipe *pipe, int valid, GM_ADDR weights, GM_ADDR qScale,
        GM_ADDR query, GM_ADDR kScale, GM_ADDR key, GM_ADDR table, GM_ADDR scores, GM_ADDR ws)
    {
        aiv = g_coreType == AscendC::AIV;
        core = AscendC::GetBlockIdx() / (aiv ? 2U : 1U);
        lane = AscendC::GetBlockIdx();
        tile = t.queryTileSize;
        groups = MAX_ROUTES / tile;
        pipe->InitBuffer(buffer, UB_BYTES);
        arena = buffer.Get<uint8_t>();
        bool validBatch = ValidEnds(t, x.ends, valid);
        uint32_t active = validBatch ? valid : 0;
        prefetch = t.hasReverse && active && active <= t.usedCoreNum &&
                   t.bitmapWords <= HOT_LIMIT / WARP;
        Request req;
        bool prepared = false;
        uint32_t earlyReaders = 0;
        if (active) {
            auto blocks = GM<int32_t>(table);
            payload = GM<uint32_t>(ws);
            keys = GM<uint16_t>(ws + t.usedCoreNum * MAX_ROUTES * TOPK * sizeof(uint32_t));
            QliV2ScoreVectorLayout layout;
            BuildScoreVectorLayout(t.indexHeads, tile, layout);
            if (aiv) {
                vec.Init(arena, layout, t.indexHeads, tile, lane, t.weightStride, t.scaleStride,
                    t.maxBlockNumPerBatch, t.sourceCapacity, GM<bfloat16_t>(weights),
                    GM<float>(qScale), GM<float>(kScale), blocks, GM<uint16_t>(scores));
                vec.AllocEvents();
            } else {
                cube.Init(pipe, arena, t.indexHeads, tile, t.keyStride, t.maxBlockNumPerBatch,
                    GM<fp8_e4m3fn_t>(query), GM<fp8_e4m3fn_t>(key), blocks);
                cube.AllocEvents();
            }
            const uint32_t jobs = active * groups;
            Shard s;
            stripes = Stripes{t.usedCoreNum, jobs};
            balanced = groups == 1 && jobs < t.usedCoreNum && jobs * 7 >= t.usedCoreNum &&
                       t.usedCoreNum % jobs != 0;
            for (uint32_t b = 0; balanced && b < active; ++b) {
                balanced = x.lengths[b] >= Stripes::UNITS * TOPK + MAX_ROUTES - 1;
            }
            // Dense stripes borrow both copy outputs. Compact stripes keep
            // the original mask layout in copyDst, untouched by partials.
            const bool dense = balanced && !stripes.Compact();
            protection = dense ? (__gm__ int *)ws : x.copyDst + MASK_START;
            protectionStride = dense ? CAP : PLAN;
            if (balanced) {
                // All partials die at the AIV barrier before Plan (including first fill).
                static_assert(Stripes::PARTS * MAX_ROUTES * TOPK <= PLAN);
                if (dense) {
                    payload = GM<uint32_t>((GM_ADDR)x.copySrc);
                    keys = GM<uint16_t>((GM_ADDR)x.copyDst);
                } else {
                    // C+B <= 1.5C int32 payload slots in ws (3B < C)
                    // and <= 8B uint16 score slots in copySrc (C <= 7B).
                    static_assert(8 * MAX_ROUTES * TOPK * sizeof(uint16_t) <= PLAN * sizeof(int));
                    keys = GM<uint16_t>((GM_ADDR)x.copySrc);
                }
                uint32_t end = stripes.Boundary(core + 1);
                for (s.job = stripes.Boundary(core) / Stripes::UNITS; s.job * Stripes::UNITS < end; ++s.job)
                    Process(s, false);
            } else {
                s.Assign(core, t.usedCoreNum, jobs);
                for (; s.job < jobs; s.job += t.usedCoreNum) Process(s, false);
            }
            if (!aiv) {
                cube.FreeEvents();
                return;
            }
            vec.FreeEvents();
            AivPhaseBarrier();
            if (jobs < t.usedCoreNum) {
                ld.Init(arena);
                if (balanced) {
                    for (uint32_t i = lane; i < jobs * tile; i += 2 * t.usedCoreNum) {
                        s.job = i % jobs;
                        Process(s, true, i / jobs);
                    }
                } else {
                    s.Assign(core, t.usedCoreNum, jobs);
                    Process(s, true);
                }
                if (groups == 1 && t.usedCoreNum >= 3U * active) {
                    const bool uniform = t.usedCoreNum % active == 0;
                    if (balanced) {
                        // Striped merges already use row-major lanes. Rotate
                        // the first idle row into the allocation role.
                        if (lane < MAX_ROUTES * active) lane += active;
                        else if (lane < (MAX_ROUTES + 1) * active) lane -= MAX_ROUTES * active;
                    } else {
                        lane = s.AllocationLane(lane, active, uniform);
                    }
                    // Keep the existing uniform schedule. For uneven shards
                    // require enough idle readers for every request.
                    const bool readers = uniform ? s.span == 4 : t.usedCoreNum >= 4U * active;
                    if (prefetch && readers) earlyReaders = EarlyReaders(t.usedCoreNum, active, t.bitmapWords);
                    if (lane / active > MAX_ROUTES && lane / active <= MAX_ROUTES + earlyReaders) {
                        Request r;
                        const uint32_t b = lane % active;
                        if (Read(r, b) && CanPrefetch(r)) {
                            const uint32_t part = lane / active - MAX_ROUTES - 1;
                            auto rev = x.reverse + uint64_t(r.row) * t.bitmapWords * WARP;
                            auto output = (__gm__ uint16_t *)(x.copyDst + uint64_t(b) * PLAN + HOT_START);
                            asc_vf_call<EarlyScore>(dim3(LANES), rev,
                                (__gm__ const uint16_t *)scores + uint64_t(b) * MAX_ROUTES * t.sourceCapacity,
                                output, earlyReaders * EARLY_TILE_WORDS * WARP, t.sourceCapacity, r.a, r.q,
                                part, earlyReaders);
                            VectorPipeBarrier();
                        }
                    }
                    if (lane < active && Read(req, lane) && !req.first && req.a <= 32 * UNION_WORDS &&
                        t.bitmapWords <= 2 * CAP / WARP && req.OwnsRow(x.rows, active)) {
                        Configure(req, true);
                        prepared = true;
                    }
                }
                GlobalWritePipeBarrier();
                AivPhaseBarrier();
            }
        }
        if (!aiv) return;
        // One AIV per active request allocates slots. The others may
        // reduce the scores of old, unprotected slots in parallel.
        if (prefetch && lane >= active) {
            Request r;
            uint32_t b = lane % active;
            if (Read(r, b) && CanPrefetch(r)) {
                uint32_t part = lane / active - 1U;
                uint32_t parts = (2U * t.usedCoreNum - 1U - b) / active;
                part += earlyReaders * EARLY_TILE_WORDS;
                GatherKeys(r, (__gm__ const uint16_t *)scores, part, parts);
            }
        }
        // Capture can pad tokens independently of the request dimension.
        uint32_t end = active ? x.ends[active - 1] : 0;
        if (!lane && end < t.totalQueryRows) ClearRange(end, t.totalQueryRows);
        for (uint32_t b = lane; b < t.batchSize; b += 2 * t.usedCoreNum) {
            bool ok = b < active && (prepared || (Read(req, b) && req.OwnsRow(x.rows, active)));
            if (!ok) {
                // Unbound requests share only the reserved scratch row.
                bool unbound = b < active && t.poolEpochs && uint32_t(x.rows[b]) == t.poolSize - 1 &&
                    x.epochs[t.poolSize - 1] == -1;
                int mode = !validBatch || (!ok && b < active && !unbound) ? -1 : 0;
                if (b < active) ClearRange(b ? x.ends[b - 1] : 0, x.ends[b]);
                asc_vf_call<Skip>(dim3(LANES), x.snap + b * 8, x.copyCounts + b, mode);
            } else {
                const bool stage = !prepared && !req.first && req.q == MAX_ROUTES &&
                    req.a <= 32 * UNION_WORDS && t.bitmapWords <= 2 * CAP / WARP;
                if (!prepared) Configure(req, stage, stage);
                Allocate(req, stage);
            }
        }
        GlobalWritePipeBarrier();
    }

private:
    __aicore__ inline void ClearRange(uint32_t begin, uint32_t end)
    {
        uint64_t offset = uint64_t(begin) * TOPK;
        asc_vf_call<Invalidate>(dim3(LANES), x.topSrc + offset, x.topDst + offset,
            x.topCounts + begin, int(end - begin));
        VectorPipeBarrier();
    }

    __aicore__ inline bool Read(Request &r, uint32_t b)
    {
        return r.Read(b, t, x.ends, x.lengths, x.rows, x.first, x.epochs) &&
            (r.a + t.kvBlockSize - 1) / t.kvBlockSize <= t.residentBlocks;
    }

    __aicore__ inline bool CanPackSlots(const Request &r, uint32_t parts) const
    {
        if (parts < 2 || r.first || r.q != MAX_ROUTES || t.indexHeads != 32 ||
            t.bitmapWords > PACKED_SLOTS / 32 || r.a > SOURCE_MASK + 1U) return false;
        // Split partitions the common causal prefix in pages. Reserve up
        // to two extra pages for the last partial page and the draft tokens.
        constexpr uint32_t limit = PACKED_TILE_TOKENS / BLOCK_SIZE - 2U;
        const uint32_t pages = (r.a - r.q + 1U) / BLOCK_SIZE;
        if (!balanced) return pages <= limit * parts;
        const uint32_t units = (stripes.rows * Stripes::UNITS + stripes.cores - 1U) / stripes.cores;
        return pages * units <= limit * Stripes::UNITS;
    }

    __aicore__ inline void Bind(const Request &r, uint32_t parts)
    {
        auto &sink = vec.Sink();
        sink.resident = x.resident + uint64_t(r.b) * t.residentBlocks;
        sink.pool = x.pool + uint64_t(r.row) * t.sourceCapacity;
        sink.src = x.topSrc;
        sink.dst = x.topDst;
        sink.counts = x.topCounts;
        sink.start = r.begin;
        sink.protection = protection + uint64_t(r.b) * protectionStride;
        sink.words = t.bitmapWords;
        sink.kvBlock = t.kvBlockSize;
        sink.pages = (r.a + t.kvBlockSize - 1) / t.kvBlockSize;
        sink.nullBlock = t.nullBlock;
        sink.first = r.first;
        // A partial payload is private to this merge. Every shard of a
        // request must agree on its encoding, including the final merger.
        sink.packed = CanPackSlots(r, parts);
    }

    __aicore__ inline void Process(Shard &s, bool merge, uint32_t row = 0)
    {
        Request r;
        uint32_t group = s.job % groups;
        uint32_t route = group * tile;
        if (!Read(r, s.job / groups) || route >= r.q) return;
        uint32_t active = r.q - route < tile ? r.q - route : tile;
        uint32_t visible = r.a - r.q + route + active;
        if (balanced) stripes.Split(s, merge ? stripes.Last(s.job * Stripes::UNITS + 1) : core, visible, active);
        else s.Split(core, visible, active);
        if (merge) {
            if (s.parts < 2) return;
            Bind(r, s.parts);
            uint32_t first = balanced ? row : lane - 2 * s.base;
            uint32_t stride = balanced ? tile : 2 * s.span;
            for (uint32_t i = first; i < active; i += stride) {
                ld.MergeRow(payload, keys, balanced ? stripes.FirstSlot(s) : s.base, s.parts, tile, i);
                vec.Sink().Publish(arena, ld.SelectedPayload(), r.begin + route + i);
            }
            return;
        }
        if (core - s.base >= s.parts) return;
        if (aiv) {
            Bind(r, s.parts);
            vec.BeginGroup(r.b, r.begin, group, active, s.parts > 1 ? s.end - s.begin : 0U,
                (uint64_t(r.b) * MAX_ROUTES + route) * t.sourceCapacity);
        }
        if (visible <= TOPK) {
            if (aiv) vec.PublishShortRows(r.q, r.a, payload, keys);
            return;
        }
        uint32_t pairBegin = s.begin / 2, pairEnd = (s.end + 1) / 2;
        if (!aiv) {
            cube.LoadQuery(uint64_t(r.begin + route) * t.indexHeads * HEAD_DIM, active * t.indexHeads);
            cube.PrefetchKeyPair(r.b, pairBegin * 2, r.a);
            if (pairBegin + 1 < pairEnd) cube.PrefetchKeyPair(r.b, pairBegin * 2 + 2, r.a);
        }
        for (uint32_t pair = pairBegin; pair < pairEnd; ++pair) {
            if (!aiv && pair + 2 < pairEnd) cube.PrefetchKeyPair(r.b, pair * 2 + 4, r.a);
            for (uint32_t page = 0; page < 2; ++page) {
                uint32_t k = pair * 2 + page;
                if (k < s.begin || k >= s.end) continue;
                uint32_t slot = cursor++ & 1U;
                if (aiv) {
                    vec.ComputeWeighted(k, s.begin, s.end, r.a, slot);
                } else {
                    uint32_t inner = r.a - k * BLOCK_SIZE;
                    if (inner > BLOCK_SIZE) inner = BLOCK_SIZE;
                    cube.ComputeQK(page, inner, slot, !page || k == s.begin);
                }
            }
            if (!aiv) cube.ReleaseKeyPair();
        }
        if (aiv) {
            uint32_t part = balanced ? stripes.FirstSlot(s) + core - s.base : core;
            vec.SelectRows(r.q, s.begin, s.end, r.a, s.parts > 1, part, payload, keys);
        } else {
            cube.ReleaseQuery();
        }
    }

    __aicore__ inline bool CanPrefetch(const Request &r) const
    {
        return prefetch && !r.first && r.WrittenMask(tile) == (1U << r.q) - 1U;
    }

    __aicore__ inline void GatherTiled(const Request &r, __gm__ const int *rev,
        __gm__ const uint16_t *scores, __gm__ uint16_t *keysOut, uint32_t slots)
    {
        auto work = arena.ReinterpretCast<uint16_t>();
        auto indices = arena.ReinterpretCast<int32_t>();
        auto source = GM<uint16_t>((GM_ADDR)scores);
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        AscendC::DataCopy(indices, GM<int32_t>((GM_ADDR)rev), slots);
        AscendC::Duplicate(work[DMA_RESULT], static_cast<uint16_t>(65535), slots);
        VectorPipeBarrier();
        for (uint32_t first = 0; first < r.a; first += DMA_SCORE_TILE) {
            // The source stride is a multiple of BLOCK_SIZE. Rounding
            // the final tile to a DMA block stays inside each row.
            const uint32_t remaining = r.a - first;
            const uint32_t count = remaining < DMA_SCORE_TILE ? remaining : DMA_SCORE_TILE;
            const uint32_t aligned = (count + 15U) & ~15U;
            AscendC::DataCopyExtParams copy{4U, aligned * 2U, (t.sourceCapacity - aligned) * 2U,
                (DMA_SCORE_TILE - aligned) / 16U, 0U};
            AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(work[DMA_SCORES], source[first], copy, pad);
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            const uint16_t n0 = remaining < 3 ? 0 : remaining - 3 < count ? remaining - 3 : count;
            const uint16_t n1 = remaining < 2 ? 0 : remaining - 2 < count ? remaining - 2 : count;
            const uint16_t n2 = remaining - 1 < count ? remaining - 1 : count;
            GatherScoreTile((__ubuf__ uint32_t *)indices.GetPhyAddr(),
                (__ubuf__ uint16_t *)work[DMA_SCORES].GetPhyAddr(),
                (__ubuf__ uint16_t *)work[DMA_RESULT].GetPhyAddr(), slots, first,
                static_cast<uint16_t>(count), n0, n1, n2);
            VectorPipeBarrier();
            SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        }
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopy(GM<uint16_t>((GM_ADDR)keysOut), work[DMA_RESULT], slots);
    }

    __aicore__ inline void GatherKeys(const Request &r, __gm__ const uint16_t *scores,
                                      uint32_t part, uint32_t parts)
    {
        uint64_t b = r.b;
        auto rev = x.reverse + uint64_t(r.row) * t.bitmapWords * WARP;
        auto keysOut = (__gm__ uint16_t *)(x.copyDst + b * PLAN + HOT_START);
        const uint32_t slots = t.bitmapWords * WARP;
        // With few readers per request, contiguous transfers beat scattered
        // loads. FE checks the plan's final protection bitmap before using
        // a key, including the slots just allocated by the other worker.
        const bool tiled = parts == 1 || (parts <= 3 && r.a <= 4 * DMA_SCORE_TILE);
        if (tiled && r.q == 4 && slots % VECTOR_U16_LANES == 0 &&
            slots <= DMA_MAX_SLOTS && r.a <= 128U * 1024U) {
            if (part == 0) GatherTiled(r, rev, scores + b * MAX_ROUTES * t.sourceCapacity, keysOut, slots);
            return;
        }
        asc_vf_call<StageScore>(dim3(LANES), (__ubuf__ int *)arena.GetPhyAddr(), rev,
            scores + b * MAX_ROUTES * t.sourceCapacity, keysOut, protection + b * protectionStride,
            t.bitmapWords, t.sourceCapacity, r.a, r.q, part, parts);
        VectorPipeBarrier();
    }

    __aicore__ inline void Configure(const Request &r, bool early, bool staged = false)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        auto cfg = work[CONFIG];
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        cfg.SetValue(0, r.row);
        cfg.SetValue(1, r.epoch);
        cfg.SetValue(2, r.q);
        cfg.SetValue(3, r.a);
        cfg.SetValue(4, r.first);
        cfg.SetValue(5, t.kvBlockSize);
        cfg.SetValue(6, t.nullBlock);
        cfg.SetValue(7, t.hotBlocks);
        cfg.SetValue(8, t.bitmapWords);
        cfg.SetValue(9, r.WrittenMask(tile));
        cfg.SetValue(10, CanPrefetch(r) ? 16 : 0);
        cfg.SetValue(11, early ? 1 : 0);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        uint64_t b = r.b, p = r.row;
        // Only the short-sequence union and <= 16K slots leave the
        // candidate window unused throughout the later scratch reuse.
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        if (!r.first && r.a <= 32 * UNION_WORDS && t.bitmapWords <= 2 * CAP / WARP) {
            AscendC::DataCopy(work[CANDIDATES], GM<int32_t>((GM_ADDR)x.slots)[p * 1024], 1024);
        }
        if (early) {
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            if (staged) StageRows(r);
            asc_vf_call<PreparePlan>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
                x.resident + b * t.residentBlocks, x.hot + b * t.hotBlocks,
                x.state + p * 4, x.counts + p, x.bits + p * t.bitmapWords,
                x.snap + b * 8, x.copyCounts + b);
            VectorPipeBarrier();
        }
    }


    __aicore__ inline void StageRows(const Request &r)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        uint64_t b = r.b, start = uint64_t(r.begin) * TOPK;
        AscendC::DataCopy(work[TEMP], GM<int32_t>((GM_ADDR)x.topSrc)[start], r.q * TOPK);
        // The mask pitch includes the error word and rounds up to 32 bytes.
        AscendC::DataCopy(work[STAGED_DST], GM<int32_t>((GM_ADDR)protection)[b * protectionStride],
                          r.q * ((t.bitmapWords + 8) & ~7U));
    }

    __aicore__ inline void Allocate(const Request &r, bool staged)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        uint64_t b = r.b, p = r.row, start = uint64_t(r.begin) * TOPK;
        if (!staged) StageRows(r);
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        asc_vf_call<Plan>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            x.resident + b * t.residentBlocks, x.hot + b * t.hotBlocks, x.pool + p * t.sourceCapacity,
            x.state + p * 4, x.slots + p * 1024, x.counts + p, x.bits + p * t.bitmapWords,
            x.snap + b * 8, x.topDst + start, x.topCounts + r.begin,
            x.copySrc + b * PLAN, x.copyDst + b * PLAN, x.copyCounts + b, x.topSrc + start);
        VectorPipeBarrier();
    }

    __gm__ int *protection;
    uint32_t protectionStride;
    Stripes stripes;
    bool balanced = false;
    bool prefetch = false;
    bool aiv;
    uint32_t lane, core, tile, groups, cursor = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::LocalTensor<uint8_t> arena;
    AscendC::GlobalTensor<uint32_t> payload;
    AscendC::GlobalTensor<uint16_t> keys;
    QliV2ScoreVector vec;
    QliV2ScoreCube cube;
    QliV2Ld ld;
};
} // namespace qlih

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_hit(
    GM_ADDR indexWeights, GM_ADDR queryDequantScale, GM_ADDR query,
    GM_ADDR indexKeyDequantScale, GM_ADDR indexKeyCache, GM_ADDR indexBlockTable,
    GM_ADDR residentBlockTable, GM_ADDR hotBlockTable, GM_ADDR actualSeqLengthsQuery,
    GM_ADDR actualSeqLengthsKey, GM_ADDR numValidRows, GM_ADDR isFirstFill,
    GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool, GM_ADDR reqEpochs, GM_ADDR rowState,
    GM_ADDR evictSlots, GM_ADDR evictCounts, GM_ADDR usedSlotBitmap, GM_ADDR slotSrcPool,
    GM_ADDR usedSlotBitmapOut, GM_ADDR scoreKeys, GM_ADDR snapshot, GM_ADDR topkSrcIds,
    GM_ADDR topkDstSlots, GM_ADDR topkMissCounts, GM_ADDR missSrcIds, GM_ADDR missDstSlots,
    GM_ADDR missCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(QlihTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    // The ACLNN binding requires aliasing for the in-place bitmap.
    (void)usedSlotBitmapOut;
    qlih::Kernel kernel;
    kernel.t = data;
    kernel.x = qlih::Inputs{
        (__gm__ int *)residentBlockTable, (__gm__ int *)hotBlockTable,
        (__gm__ int *)actualSeqLengthsQuery, (__gm__ int *)actualSeqLengthsKey,
        (__gm__ int *)isFirstFill, (__gm__ int *)reqPoolEntries, (__gm__ int *)cacheSlotsPool,
        (__gm__ int *)reqEpochs, (__gm__ int *)rowState, (__gm__ int *)evictSlots,
        (__gm__ int *)evictCounts, (__gm__ int *)usedSlotBitmap, (__gm__ int *)snapshot,
        (__gm__ int *)topkSrcIds, (__gm__ int *)topkDstSlots, (__gm__ int *)topkMissCounts,
        (__gm__ int *)missSrcIds, (__gm__ int *)missDstSlots, (__gm__ int *)missCounts, (__gm__ const int *)slotSrcPool};
    kernel.Run(&pipe, *(__gm__ int *)numValidRows, indexWeights, queryDequantScale,
        query, indexKeyDequantScale, indexKeyCache, indexBlockTable, scoreKeys, GetUserWorkspace(workspace));
}
#elif (__CCE_AICORE__ == 220) || defined(VLLM_HISPARSE_QLIH_ARCH22)
#include "arch22/qlih_metadata.h"
#include "qlih_arch22_kernel.h"

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_hit(
    GM_ADDR indexWeights, GM_ADDR queryDequantScale, GM_ADDR query,
    GM_ADDR indexKeyDequantScale, GM_ADDR indexKeyCache, GM_ADDR indexBlockTable,
    GM_ADDR residentBlockTable, GM_ADDR hotBlockTable, GM_ADDR actualSeqLengthsQuery,
    GM_ADDR actualSeqLengthsKey, GM_ADDR numValidRows, GM_ADDR isFirstFill,
    GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool, GM_ADDR reqEpochs, GM_ADDR rowState,
    GM_ADDR evictSlots, GM_ADDR evictCounts, GM_ADDR usedSlotBitmap, GM_ADDR slotSrcPool,
    GM_ADDR usedSlotBitmapOut, GM_ADDR scoreKeys, GM_ADDR snapshot, GM_ADDR topkSrcIds,
    GM_ADDR topkDstSlots, GM_ADDR topkMissCounts, GM_ADDR missSrcIds, GM_ADDR missDstSlots,
    GM_ADDR missCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(QlihTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    (void)usedSlotBitmapOut;
    (void)slotSrcPool;
    auto user = GetUserWorkspace(workspace);
    int active = *reinterpret_cast<__gm__ int32_t *>(numValidRows);
    const auto ends = qlih22::Ints(actualSeqLengthsQuery);
    bool valid = active >= 0 && uint32_t(active) <= data.batchSize;
    bool hasFour = false;
    int last = 0;
    for (int b = 0; valid && b < active; ++b) {
        const int end = ends.GetValue(b);
        valid = end >= last && end - last <= qlih22::kRoutes && uint32_t(end) <= data.totalQueryRows;
        if (valid && end - last == qlih22::kRoutes) hasFour = true;
        last = end;
    }
    if (!valid) active = 0;

    // Match Arch22WorkspaceBytes in the host tiling code.
    auto hitMaps = user + MtpC8Workspace::HitMapOffset(GetBlockNum(), data.indexHeads);
    auto routeCounts = user + MtpC8Workspace::RouteCountOffset(GetBlockNum(), data.indexHeads, data.batchSize);
    auto lengths = routeCounts + MtpC8Workspace::RouteCountBytes(data.totalQueryRows);
    const uint64_t stride = MtpC8Workspace::MetadataStride(data.batchSize) * sizeof(int32_t);
    auto capacity = lengths + stride;
    auto flags = capacity + stride;
    auto starts = flags + stride;
    auto pages = starts + stride;
    if (active) {
        if ASCEND_IS_AIV {
            PrepareMetadata(residentBlockTable, hotBlockTable, actualSeqLengthsQuery, actualSeqLengthsKey,
                            isFirstFill, reqPoolEntries, lengths, capacity, flags, starts, pages,
                            &data, active, pipe);
            SyncAll();
            CrossCoreSetFlag<LIMtpC8Common::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(METADATA_READY);
        } else {
            CrossCoreWaitFlag(METADATA_READY);
        }
        LIMtpC8Preload<LIType<int8_t, int8_t, bfloat16_t, int32_t, true, LI_LAYOUT::TND, LI_LAYOUT::PA_BSND>> op;
        op.Init(query, indexKeyCache, indexWeights, queryDequantScale, indexKeyDequantScale,
                reqPoolEntries, cacheSlotsPool, actualSeqLengthsQuery, actualSeqLengthsKey,
                lengths, starts, pages, flags, indexBlockTable, capacity, topkSrcIds, topkDstSlots,
                scoreKeys, routeCounts, user, &data, active, last, &pipe);
        op.Process();
    }
    if ASCEND_IS_AIV {
        SyncAll();
        pipe.Reset();
        using qlih22::Ints;
        GlobalTensor<uint32_t> bitmap;
        bitmap.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(pages));
        qlih22::Planner planner;
        planner.io = qlih22::IO{ends, Ints(actualSeqLengthsKey), Ints(isFirstFill), Ints(reqPoolEntries),
            Ints(cacheSlotsPool), Ints(reqEpochs), Ints(rowState), Ints(evictSlots), Ints(evictCounts),
            Ints(usedSlotBitmap), Ints(snapshot), Ints(topkSrcIds), Ints(topkDstSlots), Ints(topkMissCounts),
            Ints(missSrcIds), Ints(missDstSlots), Ints(missCounts), Ints(lengths), Ints(capacity),
            Ints(flags), Ints(routeCounts), bitmap, Ints(hitMaps)};
        planner.t = data;
        planner.Run(pipe, active, valid, hasFour);
    }
}
#endif
