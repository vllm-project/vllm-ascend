// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Packed C8 sparse flash attention using one AIC and two AIVs per group.
// The 16 x 512 NoPE query uses BF16 and the cache uses 128-token pages of
// 512 INT8 key bytes followed by four FP32 scales per token. The host limits the
// launch to 1 <= T <= 1024 and 1 <= kCols <= 4096.
// The 256/512-column tile variants use 164 KiB of AIV UB, 240 KiB of AIC L1
// at tile 512 (224 KiB at tile 256), and 64/64/128 KiB of L0A/L0B/L0C.
// Split-KV partitions in 32-column granules and merges at most eight partials
// per query row with a batch-scheduled AIV barrier.

#if defined(ASCENDC_DEBUG)
#error "sfa_nope512_main_a3 must be built in Release mode without ASCENDC_DEBUG"
#endif

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t kG = 16;
constexpr int32_t kHalfG = 8;
constexpr int32_t kD = 512;
constexpr int32_t kBlockSize = 128;
constexpr int32_t kTokenBytes = 528;      // 512 int8 + 4 * fp32 scales
constexpr int32_t kUbRowBytes = 544;      // CeilAlign(528, 32) = 17 * 32B
constexpr uint64_t kPageBytes = static_cast<uint64_t>(kBlockSize) * static_cast<uint64_t>(kTokenBytes); // 67,584 B
constexpr int32_t kMergeSlots = 4;
constexpr int32_t kBatchMaxRows = 32;
constexpr int32_t kBtWinPages = 768;      // 768 * 128 = 98,304 tokens in 3 KiB UB
constexpr int32_t kMaxCachedB = 128;
constexpr int32_t kMaxSplits = 8;

// Partial layout for Stage B Split-KV (32,896 B per (row, split))
constexpr int32_t kPartialMOff = 0;               // 16 floats = 64 B
constexpr int32_t kPartialLOff = 16;              // 16 floats = 64 B
constexpr int32_t kPartialWOff = 32;              // 16 * 512 floats = 32,768 B
constexpr int32_t kPartialFloats = 32 + kG * kD;  // 8,224 floats = 32,896 B

// Cross-core sync flags (mode 2 = intra core-group 1 AIC <-> 2 AIV)
constexpr uint32_t kSyncMode2   = 2;
constexpr uint32_t kFlagRing    = 3;
constexpr uint32_t kFlagV0C1    = 6;
constexpr uint32_t kFlagC1V1    = 7;
constexpr uint32_t kFlagV1C2    = 8;
constexpr uint32_t kFlagC2V2    = 9;

constexpr float kSoftmaxMinNum = -2.0e38f;
constexpr IsResetLoad3dConfig kLoad3dV2Cfg = {true, true};

template <int32_t kS2Tile>
struct WsLayout {
    static constexpr uint64_t kMm1Bytes   = 2ULL * kG * kS2Tile * sizeof(float);
    static constexpr uint64_t kVec1Bytes  = 2ULL * kG * kS2Tile * sizeof(bfloat16_t);
    static constexpr uint64_t kMm2Bytes   = 2ULL * kG * kD * sizeof(float);
    static constexpr uint64_t kMergeBytes = 4ULL * kS2Tile * kD * sizeof(bfloat16_t);
    static constexpr uint64_t kValidBytes = 512ULL;
    static constexpr uint64_t kCoreStride = kMm1Bytes + kVec1Bytes + kMm2Bytes + kMergeBytes + kValidBytes;
};

__aicore__ inline uint32_t sfa_align_up(uint32_t x, uint32_t a)
{
    return (x + a - 1U) / a * a;
}

template <HardEvent ev>
__aicore__ inline void sync_ev(event_t id)
{
    SetFlag<ev>(id);
    WaitFlag<ev>(id);
}

__aicore__ inline int32_t granule_to_col(int32_t g, int32_t H, int32_t kCols)
{
    if (g <= 0) return 0;
    if (g >= H) return kCols;
    int32_t col = g * 32;
    return (col < kCols) ? col : kCols;
}

struct TileInfo {
    int32_t row;
    int32_t splitIdx;
    int32_t colStart;
    int32_t tileLen;
    int32_t colAlign;
    int32_t half0;
    uint32_t loopIdx;
    bool isFirstOfSeg;
    bool isLastOfSeg;
    bool valid;
};

// ============================================================================
// AIC (Cube) Service: Dedicated 512-dim NoPE QK and PV (kS2Tile = 256 or 512)
// ============================================================================
template <int32_t kS2Tile>
struct CubeEngine {
    using WS = WsLayout<kS2Tile>;

    static constexpr uint32_t kL1KvBlockElems = 256 * 128; // 64 KiB in bf16
    static constexpr uint32_t kL0APpElems = 16384;         // 32 KiB in bf16
    static constexpr uint32_t kL0BPpElems = 16384;         // 32 KiB in bf16
    static constexpr uint32_t kL0CPpElems = 16384;         // 64 KiB in fp32

    static constexpr event_t kEvQ      = static_cast<event_t>(0);
    static constexpr event_t kEvP0     = static_cast<event_t>(1);
    static constexpr event_t kEvP1     = static_cast<event_t>(2);
    static constexpr event_t kEvL0AB0  = static_cast<event_t>(3);
    static constexpr event_t kEvKv0    = static_cast<event_t>(4);
    static constexpr event_t kEvKv1    = static_cast<event_t>(5);
    static constexpr event_t kEvKv2    = static_cast<event_t>(6);
    static constexpr event_t kEvL0AB1  = static_cast<event_t>(7);
    static constexpr event_t kEvC0     = static_cast<event_t>(0);
    static constexpr event_t kEvC1     = static_cast<event_t>(1);

    GlobalTensor<bfloat16_t> queryGm;
    GlobalTensor<bfloat16_t> kvMergeGm;
    GlobalTensor<float>      mm1ResGm;
    GlobalTensor<bfloat16_t> vec1ResGm;
    GlobalTensor<float>      mm2ResGm;

    TBuf<TPosition::A1> bufQL1;
    TBuf<TPosition::A1> bufPL1;
    TBuf<TPosition::A1> bufKVL1;
    TBuf<TPosition::A2> bufL0A;
    TBuf<TPosition::B2> bufL0B;
    TBuf<TPosition::CO1> bufL0C;

    LocalTensor<bfloat16_t> qL1;
    LocalTensor<bfloat16_t> pL1;
    LocalTensor<bfloat16_t> kvL1;
    LocalTensor<bfloat16_t> aL0PP;
    LocalTensor<bfloat16_t> bL0PP;
    LocalTensor<float>      cL0PP;

    int32_t qRowStride = 0;
    int32_t loadedQRow = -1;
    uint32_t kvL1Iter = 0;
    uint32_t pL1Iter = 0;
    uint32_t abL0Iter = 0;
    uint32_t cL0Iter = 0;

    __aicore__ inline event_t kvEv(uint32_t slot) const
    {
        return (slot == 0) ? kEvKv0 : ((slot == 1) ? kEvKv1 : kEvKv2);
    }
    __aicore__ inline event_t pEv(uint32_t slot) const
    {
        return (slot == 0) ? kEvP0 : kEvP1;
    }
    __aicore__ inline event_t l0Ev(uint32_t slot) const
    {
        return (slot == 0) ? kEvL0AB0 : kEvL0AB1;
    }
    __aicore__ inline event_t cEv(uint32_t slot) const
    {
        return (slot == 0) ? kEvC0 : kEvC1;
    }

    __aicore__ inline void Init(TPipe* pipe, GM_ADDR qPtr, GM_ADDR coreWs, int32_t qStride)
    {
        qRowStride = qStride;
        loadedQRow = -1;
        kvL1Iter = 0;
        pL1Iter = 0;
        abL0Iter = 0;
        cL0Iter = 0;

        queryGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qPtr));
        mm1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coreWs));
        vec1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(coreWs + WS::kMm1Bytes));
        mm2ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coreWs + WS::kMm1Bytes + WS::kVec1Bytes));
        kvMergeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
            coreWs + WS::kMm1Bytes + WS::kVec1Bytes + WS::kMm2Bytes));

        pipe->InitBuffer(bufQL1, kG * kD * sizeof(bfloat16_t));
        pipe->InitBuffer(bufPL1, 2 * kG * kS2Tile * sizeof(bfloat16_t));
        pipe->InitBuffer(bufKVL1, 3 * kL1KvBlockElems * sizeof(bfloat16_t));
        pipe->InitBuffer(bufL0A, 2 * kL0APpElems * sizeof(bfloat16_t));
        pipe->InitBuffer(bufL0B, 2 * kL0BPpElems * sizeof(bfloat16_t));
        pipe->InitBuffer(bufL0C, 2 * kL0CPpElems * sizeof(float));

        qL1 = bufQL1.Get<bfloat16_t>();
        pL1 = bufPL1.Get<bfloat16_t>();
        kvL1 = bufKVL1.Get<bfloat16_t>();
        aL0PP = bufL0A.Get<bfloat16_t>();
        bL0PP = bufL0B.Get<bfloat16_t>();
        cL0PP = bufL0C.Get<float>();

        SetFlag<HardEvent::MTE1_MTE2>(kEvQ);
        SetFlag<HardEvent::MTE1_MTE2>(kEvP0);
        SetFlag<HardEvent::MTE1_MTE2>(kEvP1);
        SetFlag<HardEvent::MTE1_MTE2>(kEvKv0);
        SetFlag<HardEvent::MTE1_MTE2>(kEvKv1);
        SetFlag<HardEvent::MTE1_MTE2>(kEvKv2);
        SetFlag<HardEvent::M_MTE1>(kEvL0AB0);
        SetFlag<HardEvent::M_MTE1>(kEvL0AB1);
        SetFlag<HardEvent::FIX_M>(kEvC0);
        SetFlag<HardEvent::FIX_M>(kEvC1);
    }

    __aicore__ inline void Finalize()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(kEvQ);
        WaitFlag<HardEvent::MTE1_MTE2>(kEvP0);
        WaitFlag<HardEvent::MTE1_MTE2>(kEvP1);
        WaitFlag<HardEvent::MTE1_MTE2>(kEvKv0);
        WaitFlag<HardEvent::MTE1_MTE2>(kEvKv1);
        WaitFlag<HardEvent::MTE1_MTE2>(kEvKv2);
        WaitFlag<HardEvent::M_MTE1>(kEvL0AB0);
        WaitFlag<HardEvent::M_MTE1>(kEvL0AB1);
        WaitFlag<HardEvent::FIX_M>(kEvC0);
        WaitFlag<HardEvent::FIX_M>(kEvC1);
    }

    __aicore__ inline void CopyGmNdToL1(
        LocalTensor<bfloat16_t>& dstL1,
        GlobalTensor<bfloat16_t>& srcGm,
        uint32_t nVal,
        uint32_t dVal,
        uint32_t srcDStride)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = nVal;
        p.dValue = dVal;
        p.srcDValue = srcDStride;
        p.dstNzC0Stride = sfa_align_up(nVal, 16U);
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        p.srcNdMatrixStride = 0;
        DataCopy(dstL1, srcGm, p);
    }

    __aicore__ inline void LoadMm1A(
        LocalTensor<bfloat16_t>& aL0,
        const LocalTensor<bfloat16_t>& aL1Chunk,
        uint32_t kSize)
    {
        LoadData3DParamsV2<bfloat16_t> p;
        p.l1H = 1;
        p.l1W = 16;
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = 16;
        p.kExtension = kSize;
        p.mStartPt = 0;
        p.kStartPt = 0;
        p.strideH = 1;
        p.strideW = 1;
        p.filterW = 1;
        p.filterSizeW = 0;
        p.filterH = 1;
        p.filterSizeH = 0;
        p.dilationFilterH = 1;
        p.dilationFilterW = 1;
        p.fMatrixCtrl = 0;
        p.channelSize = kSize;
        p.enTranspose = 0;
        LoadData<bfloat16_t, kLoad3dV2Cfg>(aL0, aL1Chunk, p);
    }

    __aicore__ inline void LoadMm1B(
        LocalTensor<bfloat16_t>& bL0,
        const LocalTensor<bfloat16_t>& bL1Chunk,
        uint32_t kSize,
        uint32_t nAlign)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (nAlign / 16U) * (kSize / 16U);
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(bL0, bL1Chunk, p);
    }

    __aicore__ inline void ComputeMm1Clean(const TileInfo& tile)
    {
        if (tile.row != loadedQRow) {
            WaitFlag<HardEvent::MTE1_MTE2>(kEvQ);
            GlobalTensor<bfloat16_t> qRowGm =
                queryGm[static_cast<uint64_t>(tile.row) * static_cast<uint64_t>(qRowStride)];
            CopyGmNdToL1(qL1, qRowGm, kG, kD, kD);
            SetFlag<HardEvent::MTE2_MTE1>(kEvQ);
            WaitFlag<HardEvent::MTE2_MTE1>(kEvQ);
            loadedQRow = tile.row;
        } else {
            WaitFlag<HardEvent::MTE1_MTE2>(kEvQ);
        }

        const uint32_t nSize = static_cast<uint32_t>(tile.tileLen);
        const uint32_t colAlign = static_cast<uint32_t>(tile.colAlign);
        const uint32_t nL1Loops = (nSize + 127U) / 128U;
        const uint64_t mergeSlotBase = static_cast<uint64_t>(tile.loopIdx % kMergeSlots) * kS2Tile * kD;
        const uint64_t mm1SlotBase = static_cast<uint64_t>(tile.loopIdx % 2U) * kG * kS2Tile;

        for (uint32_t nL1 = 0; nL1 < nL1Loops; ++nL1) {
            const uint32_t nL1Size = (nL1 + 1U == nL1Loops) ? (nSize - nL1 * 128U) : 128U;
            const uint32_t nL1Align = sfa_align_up(nL1Size, 16U);

            const uint32_t cSlot = cL0Iter % 2U;
            LocalTensor<float> cL0 = cL0PP[cSlot * kL0CPpElems];

            uint32_t kbArr[2];
            DataCopyParams cpK;
            cpK.blockCount = 16;
            cpK.blockLen = static_cast<uint16_t>(nL1Size);
            cpK.srcStride = static_cast<uint16_t>(kS2Tile - nL1Size);
            cpK.dstStride = static_cast<uint16_t>(nL1Align - nL1Size);

            for (uint32_t kL1 = 0; kL1 < 2U; ++kL1) {
                uint32_t kb = kvL1Iter % 3U;
                ++kvL1Iter;
                kbArr[kL1] = kb;
                WaitFlag<HardEvent::MTE1_MTE2>(kvEv(kb));
                DataCopy(kvL1[kb * kL1KvBlockElems],
                         kvMergeGm[mergeSlotBase + kL1 * 256U * kS2Tile + nL1 * 128U * 16U],
                         cpK);
                SetFlag<HardEvent::MTE2_MTE1>(kvEv(kb));
            }

            WaitFlag<HardEvent::FIX_M>(cEv(cSlot));
            for (uint32_t kL1 = 0; kL1 < 2U; ++kL1) {
                const uint32_t kb = kbArr[kL1];
                WaitFlag<HardEvent::MTE2_MTE1>(kvEv(kb));
                LocalTensor<bfloat16_t> bL1 = kvL1[kb * kL1KvBlockElems];

                for (uint32_t kL0 = 0; kL0 < 2U; ++kL0) {
                    const uint32_t abSlot = abL0Iter % 2U;
                    WaitFlag<HardEvent::M_MTE1>(l0Ev(abSlot));
                    LocalTensor<bfloat16_t> aL0 = aL0PP[abSlot * kL0APpElems];
                    LocalTensor<bfloat16_t> bL0 = bL0PP[abSlot * kL0BPpElems];
                    LoadMm1A(aL0, qL1[(kL1 * 2U + kL0) * 128U * kG], 128U);
                    LoadMm1B(bL0, bL1[kL0 * 128U * nL1Align], 128U, nL1Align);
                    SetFlag<HardEvent::MTE1_M>(l0Ev(abSlot));
                    WaitFlag<HardEvent::MTE1_M>(l0Ev(abSlot));

                    MmadParams mm;
                    mm.m = kG;
                    mm.n = nL1Align;
                    mm.k = 128U;
                    mm.cmatrixSource = false;
                    mm.cmatrixInitVal = (kL1 == 0U && kL0 == 0U);
                    mm.unitFlag = (kL1 == 1U && kL0 == 1U) ? 0b11 : 0b10;
                    Mmad(cL0, aL0, bL0, mm);
                    if ((mm.m / 16U) * (mm.n / 16U) < 10U) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(l0Ev(abSlot));
                    ++abL0Iter;
                }
                SetFlag<HardEvent::MTE1_MTE2>(kvEv(kb));
            }

            FixpipeParamsV220 fx;
            fx.mSize = kG;
            fx.nSize = nL1Align;
            fx.srcStride = kG;
            fx.ndNum = 1;
            fx.dstStride = colAlign;
            fx.unitFlag = 0b11;
            Fixpipe(mm1ResGm[mm1SlotBase + nL1 * 128U], cL0, fx);
            SetFlag<HardEvent::FIX_M>(cEv(cSlot));
            ++cL0Iter;
        }
        SetFlag<HardEvent::MTE1_MTE2>(kEvQ);
    }

    __aicore__ inline void IssueMm2VLoad(
        uint32_t kb,
        uint32_t nL1,
        uint32_t k1,
        uint32_t k1Size,
        uint64_t mergeSlotBase)
    {
        const uint32_t kL0Loops = (k1Size + 127U) / 128U;
        WaitFlag<HardEvent::MTE1_MTE2>(kvEv(kb));
        LocalTensor<bfloat16_t> bL1 = kvL1[kb * kL1KvBlockElems];
        for (uint32_t kL0 = 0; kL0 < kL0Loops; ++kL0) {
            const uint32_t kL0Size = (kL0 + 1U == kL0Loops) ? (k1Size - kL0 * 128U) : 128U;
            const uint32_t kL0Align = sfa_align_up(kL0Size, 16U);
            DataCopyParams cpV;
            cpV.blockCount = 8;
            cpV.blockLen = static_cast<uint16_t>(kL0Size);
            cpV.srcStride = static_cast<uint16_t>(kS2Tile - kL0Size);
            cpV.dstStride = static_cast<uint16_t>(kL0Align - kL0Size);
            DataCopy(bL1[kL0 * 128U * 128U],
                     kvMergeGm[mergeSlotBase + nL1 * 128U * kS2Tile + (k1 * 2U + kL0) * 128U * 16U],
                     cpV);
        }
        SetFlag<HardEvent::MTE2_MTE1>(kvEv(kb));
    }

    __aicore__ inline void ComputeMm2(const TileInfo& tile)
    {
        const uint32_t kSize = static_cast<uint32_t>(tile.tileLen);
        const uint32_t colAlign = static_cast<uint32_t>(tile.colAlign);
        const uint32_t kL1Loops = (kSize + 255U) / 256U;
        const uint64_t mergeSlotBase = static_cast<uint64_t>(tile.loopIdx % kMergeSlots) * kS2Tile * kD;
        const uint64_t vec1SlotBase = static_cast<uint64_t>(tile.loopIdx % 2U) * kG * kS2Tile;
        const uint64_t mm2SlotBase = static_cast<uint64_t>(tile.loopIdx % 2U) * kG * kD;

        const uint32_t pa = pL1Iter % 2U;
        ++pL1Iter;
        WaitFlag<HardEvent::MTE1_MTE2>(pEv(pa));
        LocalTensor<bfloat16_t> aL1 = pL1[pa * (kG * kS2Tile)];
        GlobalTensor<bfloat16_t> pSrcGm = vec1ResGm[vec1SlotBase];
        CopyGmNdToL1(aL1, pSrcGm, kG, kSize, colAlign);
        SetFlag<HardEvent::MTE2_MTE1>(pEv(pa));

        const uint32_t totalChunks = 4U * kL1Loops;
        uint32_t curKb = kvL1Iter % 3U;
        ++kvL1Iter;
        const uint32_t firstK1Size = (kL1Loops == 1U) ? kSize : 256U;
        IssueMm2VLoad(curKb, 0, 0, firstK1Size, mergeSlotBase);

        WaitFlag<HardEvent::MTE2_MTE1>(pEv(pa));

        uint32_t chunkIdx = 0;
        for (uint32_t nL1 = 0; nL1 < 4U; ++nL1) {
            const uint32_t cSlot = cL0Iter % 2U;
            LocalTensor<float> cL0 = cL0PP[cSlot * kL0CPpElems];
            WaitFlag<HardEvent::FIX_M>(cEv(cSlot));

            for (uint32_t k1 = 0; k1 < kL1Loops; ++k1) {
                const uint32_t k1Size = (k1 + 1U == kL1Loops) ? (kSize - k1 * 256U) : 256U;
                const uint32_t kL0Loops = (k1Size + 127U) / 128U;

                uint32_t nextKb = 0;
                if (chunkIdx + 1U < totalChunks) {
                    const uint32_t nxt = chunkIdx + 1U;
                    const uint32_t nxtN = nxt / kL1Loops;
                    const uint32_t nxtK1 = nxt % kL1Loops;
                    const uint32_t nxtK1Size = (nxtK1 + 1U == kL1Loops) ? (kSize - nxtK1 * 256U) : 256U;
                    nextKb = kvL1Iter % 3U;
                    ++kvL1Iter;
                    IssueMm2VLoad(nextKb, nxtN, nxtK1, nxtK1Size, mergeSlotBase);
                }

                WaitFlag<HardEvent::MTE2_MTE1>(kvEv(curKb));
                LocalTensor<bfloat16_t> bL1 = kvL1[curKb * kL1KvBlockElems];

                for (uint32_t kL0 = 0; kL0 < kL0Loops; ++kL0) {
                    const uint32_t kL0Size = (kL0 + 1U == kL0Loops) ? (k1Size - kL0 * 128U) : 128U;
                    const uint32_t kL0Align = sfa_align_up(kL0Size, 16U);
                    const uint32_t abSlot = abL0Iter % 2U;
                    WaitFlag<HardEvent::M_MTE1>(l0Ev(abSlot));
                    LocalTensor<bfloat16_t> bL0 = bL0PP[abSlot * kL0BPpElems];
                    LocalTensor<bfloat16_t> aL0 = aL0PP[abSlot * kL0APpElems];

                    LoadData3DParamsV2<bfloat16_t> pb;
                    pb.l1H = kL0Align / 16U;
                    pb.l1W = 16;
                    pb.padList[0] = 0;
                    pb.padList[1] = 0;
                    pb.padList[2] = 0;
                    pb.padList[3] = 255;
                    pb.mExtension = kL0Align;
                    pb.kExtension = 128;
                    pb.mStartPt = 0;
                    pb.kStartPt = 0;
                    pb.strideH = 1;
                    pb.strideW = 1;
                    pb.filterW = 1;
                    pb.filterSizeW = false;
                    pb.filterH = 1;
                    pb.filterSizeH = false;
                    pb.dilationFilterH = 1;
                    pb.dilationFilterW = 1;
                    pb.enTranspose = 1;
                    pb.fMatrixCtrl = 0;
                    pb.channelSize = 128;
                    LoadData<bfloat16_t, kLoad3dV2Cfg>(bL0, bL1[kL0 * 128U * 128U], pb);

                    LoadData3DParamsV2<bfloat16_t> pa3d;
                    pa3d.l1H = 1;
                    pa3d.l1W = 16;
                    pa3d.padList[0] = 0;
                    pa3d.padList[1] = 0;
                    pa3d.padList[2] = 0;
                    pa3d.padList[3] = 255;
                    pa3d.mExtension = kG;
                    pa3d.kExtension = kL0Align;
                    pa3d.mStartPt = 0;
                    pa3d.kStartPt = 0;
                    pa3d.strideH = 1;
                    pa3d.strideW = 1;
                    pa3d.filterW = 1;
                    pa3d.filterSizeW = false;
                    pa3d.filterH = 1;
                    pa3d.filterSizeH = false;
                    pa3d.dilationFilterH = 1;
                    pa3d.dilationFilterW = 1;
                    pa3d.enTranspose = 0;
                    pa3d.fMatrixCtrl = 0;
                    pa3d.channelSize = kL0Align;
                    LoadData<bfloat16_t, kLoad3dV2Cfg>(aL0, aL1[(k1 * 2U + kL0) * 128U * kG], pa3d);

                    SetFlag<HardEvent::MTE1_M>(l0Ev(abSlot));
                    WaitFlag<HardEvent::MTE1_M>(l0Ev(abSlot));

                    const bool isFirst = (k1 == 0U && kL0 == 0U);
                    const bool isLast = (k1 + 1U == kL1Loops && kL0 + 1U == kL0Loops);
                    MmadParams mm;
                    mm.m = kG;
                    mm.n = 128;
                    mm.k = kL0Size;
                    mm.cmatrixInitVal = isFirst;
                    mm.cmatrixSource = false;
                    mm.unitFlag = isLast ? 0b11 : 0b10;
                    Mmad(cL0, aL0, bL0, mm);
                    if ((mm.m / 16U) * (mm.n / 16U) < 10U) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(l0Ev(abSlot));
                    ++abL0Iter;
                }

                SetFlag<HardEvent::MTE1_MTE2>(kvEv(curKb));
                curKb = nextKb;
                ++chunkIdx;
            }

            FixpipeParamsV220 fx;
            fx.mSize = kG;
            fx.nSize = 128;
            fx.srcStride = kG;
            fx.dstStride = kD;
            fx.ndNum = 1;
            fx.unitFlag = 0b11;
            Fixpipe(mm2ResGm[mm2SlotBase + nL1 * 128U], cL0, fx);
            SetFlag<HardEvent::FIX_M>(cEv(cSlot));
            ++cL0Iter;
        }
        SetFlag<HardEvent::MTE1_MTE2>(pEv(pa));
    }
};

// ============================================================================
// AIV (Vector) Service: Fused Cast+NZ + Direct Softmax + Ping-Pong Fused Reduce
// ============================================================================
template <int32_t kS2Tile>
struct VecEngine {
    using WS = WsLayout<kS2Tile>;

    TBuf<QuePosition::VECCALC> metaTBuf;     // 4,096 B
    TBuf<QuePosition::VECCALC> idxTBuf;      // 1,024 B
    TBuf<QuePosition::VECCALC> oAccTBuf;     // 16,384 B
    TBuf<QuePosition::VECCALC> statsTBuf;    // 4,096 B

    TBuf<QuePosition::VECCALC> rawKvTBuf;    // 35,840 B
    TBuf<QuePosition::VECCALC> fp16TBuf;     // 32,768 B
    TBuf<QuePosition::VECCALC> fp32TBuf;     // 32,768 B
    TBuf<QuePosition::VECCALC> scaleTBuf;    // 6,144 B
    TBuf<QuePosition::VECCALC> nzOutTBuf;    // 34,816 B

    LocalTensor<uint8_t>  metaRaw;
    LocalTensor<int32_t>  qCumUb;
    LocalTensor<int32_t>  kvLenUb;
    LocalTensor<int32_t>  btUb;
    LocalTensor<uint8_t>  idxRaw;
    LocalTensor<int32_t>  idxUb;
    LocalTensor<float>    oAccUb;
    LocalTensor<float>    statsF;

    LocalTensor<float>   mRunUb;
    LocalTensor<float>   lRunUb;
    LocalTensor<float>   mCurUb;
    LocalTensor<float>   lCurUb;
    LocalTensor<float>   expRing[2];
    LocalTensor<float>   mFinalRing[2];
    LocalTensor<float>   lFinalRing[2];
    LocalTensor<float>   oneUb;
    LocalTensor<float>   lDefaultUb;
    LocalTensor<float>   brcbUb;
    LocalTensor<int32_t> validWriteUb;
    LocalTensor<int32_t> validReadUb;
    LocalTensor<float>   negInfUb;

    __gm__ uint8_t*  idxRawPtr = nullptr;
    __gm__ uint8_t*  btRawPtr = nullptr;
    __gm__ uint8_t*  qCumRawPtr = nullptr;
    __gm__ uint8_t*  kvLenRawPtr = nullptr;

    GlobalTensor<int8_t>     kvGmAll;
    GlobalTensor<float>      mm1ResGm;
    GlobalTensor<bfloat16_t> vec1ResGm;
    GlobalTensor<float>      mm2ResGm;
    GlobalTensor<bfloat16_t> kvMergeGm;
    GlobalTensor<int32_t>    kvValidGm;
    GlobalTensor<bfloat16_t> outGm;
    GlobalTensor<float>      partialGm;

    int32_t subIdx = 0;
    int32_t headBase = 0;
    int32_t B = 0;
    int32_t numPages = 0;
    int32_t tableCols = 0;
    int32_t idxStride0 = 0;
    int32_t btStride0 = 0;
    int32_t outRowStride = 0;
    int32_t sparseMode = 3;
    int32_t useSplitKV = 0;
    int32_t splitsPerRow = 1;
    float   scaleValue = 1.0f;

    int32_t cachedMetaWinStart = -1;
    int32_t cachedMetaWinLen = 0;
    int32_t cachedRow = -1;
    int32_t cachedRowBatch = -1;
    int64_t cachedCausalLimit = 0;
    bool    cachedRowActive = false;
    int32_t cachedBtBatch = -1;
    int32_t cachedBtWinStart = -1;
    int32_t cachedBtWinLen = 0;

    bool v1SegHasValid = false;
    bool tileHasValid[2] = {false, false};
    bool tileIsFirstValid[2] = {false, false};
    bool segHadAnyValid[2] = {false, false};

    bool nzMte3InFlight = false;
    bool validMte3InFlight = false;

    static constexpr event_t kEvRaw0      = static_cast<event_t>(0);
    static constexpr event_t kEvRaw1      = static_cast<event_t>(1);
    static constexpr event_t kEvNzMte3    = static_cast<event_t>(2);
    static constexpr event_t kEvMeta      = static_cast<event_t>(3);
    static constexpr event_t kEvValidMte3 = static_cast<event_t>(4);
    static constexpr event_t kEvMm1       = static_cast<event_t>(5);
    static constexpr event_t kEvMm2       = static_cast<event_t>(6);
    static constexpr event_t kEvPartMte3  = static_cast<event_t>(7);

    __aicore__ inline void WaitNzMte3()
    {
        if (nzMte3InFlight) {
            WaitFlag<HardEvent::MTE3_V>(kEvNzMte3);
            nzMte3InFlight = false;
        }
    }

    __aicore__ inline void WaitValidMte3()
    {
        if (validMte3InFlight) {
            WaitFlag<HardEvent::MTE3_S>(kEvValidMte3);
            validMte3InFlight = false;
        }
    }

    __aicore__ inline void Init(
        TPipe* pipe,
        GM_ADDR kvPtr,
        GM_ADDR idxPtr,
        GM_ADDR btPtr,
        GM_ADDR actQPtr,
        GM_ADDR actKvPtr,
        GM_ADDR outPtr,
        GM_ADDR partPtr,
        GM_ADDR coreWs,
        int32_t subBlockId,
        int32_t batchSize,
        int32_t nPages,
        int32_t tCols,
        int32_t iStride0,
        int32_t bStride0,
        int32_t oRowStride,
        int32_t sMode,
        int32_t splitFlag,
        int32_t nSplitsPerRow,
        float   scale)
    {
        subIdx = subBlockId;
        headBase = subBlockId * kHalfG;
        B = batchSize;
        numPages = nPages;
        tableCols = tCols;
        idxStride0 = iStride0;
        btStride0 = bStride0;
        outRowStride = oRowStride;
        sparseMode = sMode;
        useSplitKV = splitFlag;
        splitsPerRow = nSplitsPerRow;
        scaleValue = scale;

        idxRawPtr = reinterpret_cast<__gm__ uint8_t*>(idxPtr);
        btRawPtr = reinterpret_cast<__gm__ uint8_t*>(btPtr);
        qCumRawPtr = reinterpret_cast<__gm__ uint8_t*>(actQPtr);
        kvLenRawPtr = reinterpret_cast<__gm__ uint8_t*>(actKvPtr);

        kvGmAll.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(kvPtr));
        mm1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coreWs));
        vec1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(coreWs + WS::kMm1Bytes));
        mm2ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coreWs + WS::kMm1Bytes + WS::kVec1Bytes));
        kvMergeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
            coreWs + WS::kMm1Bytes + WS::kVec1Bytes + WS::kMm2Bytes));
        kvValidGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            coreWs + WS::kMm1Bytes + WS::kVec1Bytes + WS::kMm2Bytes + WS::kMergeBytes));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outPtr));
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partPtr));

        pipe->InitBuffer(metaTBuf, 4096);
        pipe->InitBuffer(idxTBuf, 1024);
        pipe->InitBuffer(oAccTBuf, kHalfG * kD * sizeof(float));
        pipe->InitBuffer(statsTBuf, 4096);

        pipe->InitBuffer(rawKvTBuf, 35840);
        pipe->InitBuffer(fp16TBuf, 32768);
        pipe->InitBuffer(fp32TBuf, 32768);
        pipe->InitBuffer(scaleTBuf, 6144);
        pipe->InitBuffer(nzOutTBuf, 34816);

        metaRaw = metaTBuf.Get<uint8_t>();
        qCumUb = metaRaw[0].ReinterpretCast<int32_t>();
        kvLenUb = metaRaw[512].ReinterpretCast<int32_t>();
        btUb = metaRaw[1024].ReinterpretCast<int32_t>();
        idxRaw = idxTBuf.Get<uint8_t>();
        idxUb = idxRaw.ReinterpretCast<int32_t>();
        oAccUb = oAccTBuf.Get<float>();
        statsF = statsTBuf.Get<float>();

        mRunUb        = statsF[0 * 64];
        lRunUb        = statsF[1 * 64];
        mCurUb        = statsF[2 * 64];
        lCurUb        = statsF[3 * 64];
        expRing[0]    = statsF[4 * 64];
        expRing[1]    = statsF[5 * 64];
        mFinalRing[0] = statsF[6 * 64];
        mFinalRing[1] = statsF[7 * 64];
        lFinalRing[0] = statsF[8 * 64];
        lFinalRing[1] = statsF[9 * 64];
        oneUb         = statsF[10 * 64];
        lDefaultUb    = statsF[11 * 64];
        brcbUb        = statsF[12 * 64];
        validWriteUb  = statsF[13 * 64].ReinterpretCast<int32_t>();
        validReadUb   = statsF[14 * 64].ReinterpretCast<int32_t>();
        negInfUb      = statsF[15 * 64];

        Duplicate(oneUb, 1.0f, 64);
        Duplicate(lDefaultUb, 0.0f, 64);
        Duplicate(negInfUb, -3.402823466e+38f, 64);
        PipeBarrier<PIPE_V>();

        LoadMetaWindow(0);
    }

    __aicore__ inline void FinalizeMain()
    {
        WaitNzMte3();
        WaitValidMte3();
    }

    __aicore__ inline void LoadMetaWindow(int32_t bStart)
    {
        int32_t cnt = B - bStart;
        if (cnt > kMaxCachedB) cnt = kMaxCachedB;
        if (cnt <= 0) {
            cachedMetaWinStart = bStart;
            cachedMetaWinLen = 0;
            return;
        }
        const uint32_t nBytes = static_cast<uint32_t>(cnt) * 4U;
        GlobalTensor<uint8_t> gQ;
        GlobalTensor<uint8_t> gKv;
        gQ.SetGlobalBuffer(qCumRawPtr + static_cast<uint64_t>(bStart) * 4ULL);
        gKv.SetGlobalBuffer(kvLenRawPtr + static_cast<uint64_t>(bStart) * 4ULL);
        DataCopyExtParams cp{1, nBytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(metaRaw[0], gQ, cp, pad);
        DataCopyPad(metaRaw[512], gKv, cp, pad);
        sync_ev<HardEvent::MTE2_S>(kEvMeta);
        cachedMetaWinStart = bStart;
        cachedMetaWinLen = cnt;
    }

    __aicore__ inline void ResolveRow(int32_t row)
    {
        if (row == cachedRow) return;
        cachedRow = row;
        cachedRowBatch = -1;
        cachedCausalLimit = 0;
        cachedRowActive = false;

        int64_t prevQ = 0;
        for (int64_t winStart = 0; winStart < static_cast<int64_t>(B); winStart += static_cast<int64_t>(kMaxCachedB)) {
            const int32_t winStart32 = static_cast<int32_t>(winStart);
            if (cachedMetaWinStart != winStart32) {
                sync_ev<HardEvent::S_MTE2>(kEvMeta);
                LoadMetaWindow(winStart32);
            }
            for (int32_t i = 0; i < cachedMetaWinLen; ++i) {
                int64_t qCum = static_cast<int64_t>(qCumUb.GetValue(i));
                if (qCum > static_cast<int64_t>(row)) {
                    int64_t qLen = qCum - prevQ;
                    int64_t rInReq = static_cast<int64_t>(row) - prevQ;
                    int64_t kvLen = static_cast<int64_t>(kvLenUb.GetValue(i));
                    cachedRowBatch = winStart32 + i;
                    if (qLen > 0 && kvLen > 0) {
                        int64_t lim = kvLen;
                        if (sparseMode == 3) {
                            lim = kvLen - qLen + rInReq + 1;
                            if (lim < 0) lim = 0;
                            if (lim > kvLen) lim = kvLen;
                        }
                        cachedCausalLimit = lim;
                        cachedRowActive = (lim > 0);
                    }
                    return;
                }
                if (qCum > prevQ) prevQ = qCum;
            }
        }
    }

    __aicore__ inline void LoadBtWindow(int32_t batch, int32_t winStart)
    {
        int32_t cnt = tableCols - winStart;
        if (cnt > kBtWinPages) cnt = kBtWinPages;
        if (cnt <= 0) {
            cachedBtBatch = batch;
            cachedBtWinStart = winStart;
            cachedBtWinLen = 0;
            return;
        }
        const uint64_t byteOff = (static_cast<uint64_t>(batch) * static_cast<uint64_t>(btStride0) +
                                  static_cast<uint64_t>(winStart)) * 4ULL;
        GlobalTensor<uint8_t> gBt;
        gBt.SetGlobalBuffer(btRawPtr + byteOff);
        DataCopyExtParams cp{1, static_cast<uint32_t>(cnt) * 4U, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        sync_ev<HardEvent::S_MTE2>(kEvMeta);
        DataCopyPad(metaRaw[1024], gBt, cp, pad);
        sync_ev<HardEvent::MTE2_S>(kEvMeta);
        cachedBtBatch = batch;
        cachedBtWinStart = winStart;
        cachedBtWinLen = cnt;
    }

    __aicore__ inline int32_t LookupPhysPageFast(int32_t logicalPage, bool fullBtInUb)
    {
        if (unlikely(logicalPage < 0 || logicalPage >= tableCols)) {
            return -1;
        }
        if (likely(fullBtInUb)) {
            int32_t phys = btUb.GetValue(logicalPage);
            return (likely(phys >= 0 && phys < numPages)) ? phys : -1;
        }
        if (cachedBtBatch != cachedRowBatch ||
            logicalPage < cachedBtWinStart ||
            logicalPage >= cachedBtWinStart + cachedBtWinLen) {
            int32_t winStart = (logicalPage / kBtWinPages) * kBtWinPages;
            LoadBtWindow(cachedRowBatch, winStart);
        }
        int32_t phys = btUb.GetValue(logicalPage - cachedBtWinStart);
        return (phys >= 0 && phys < numPages) ? phys : -1;
    }

    // Single-read id1 fast path for both contiguous 4-pool bursts and 2-slot strided rand1 gather!
    __aicore__ inline int32_t FillRawBatchMte2(
        int32_t bufIdx,
        int32_t& i,
        int32_t subLen,
        bool fullBtInUb,
        LocalTensor<int8_t>& rawBase)
    {
        const event_t rawEv = (bufIdx == 0) ? kEvRaw0 : kEvRaw1;
        WaitFlag<HardEvent::V_MTE2>(rawEv);

        const int32_t bufOff = bufIdx * (kBatchMaxRows * kUbRowBytes);
        const DataCopyPadExtParams<int8_t> pad16{true, 0, 16, 0};
        const int64_t lim = cachedCausalLimit;
        int32_t batchCnt = 0;

        while (i < subLen && batchCnt < kBatchMaxRows) {
            const int32_t id0 = idxUb.GetValue(i);
            if (unlikely(id0 < 0 || static_cast<int64_t>(id0) >= lim)) {
                ++i;
                continue;
            }
            const int32_t lp0 = id0 >> 7;
            const int32_t ip0 = id0 & 127;
            const int32_t pp0 = LookupPhysPageFast(lp0, fullBtInUb);
            if (unlikely(pp0 < 0)) {
                ++i;
                continue;
            }

            const uint64_t gmOff0 = static_cast<uint64_t>(pp0) * kPageBytes +
                                    static_cast<uint64_t>(ip0) * static_cast<uint64_t>(kTokenBytes);

            const int32_t remBatch = kBatchMaxRows - batchCnt;
            const int32_t remSub = subLen - i;
            if (likely(remBatch >= 2 && remSub >= 2)) {
                const int32_t id1 = idxUb.GetValue(i + 1);
                if (id1 == id0 + 1 && ip0 < 127 && static_cast<int64_t>(id1) < lim) {
                    // Contiguous in-page run (4-pool / multi-pool / tail!)
                    int32_t maxRun = (remBatch < remSub) ? remBatch : remSub;
                    if (kBlockSize - ip0 < maxRun) maxRun = kBlockSize - ip0;
                    const int64_t remCausal = lim - static_cast<int64_t>(id0);
                    if (remCausal < static_cast<int64_t>(maxRun)) maxRun = static_cast<int32_t>(remCausal);

                    int32_t run = 2;
                    if (likely(maxRun >= 4 &&
                               idxUb.GetValue(i + 2) == id0 + 2 &&
                               idxUb.GetValue(i + 3) == id0 + 3)) {
                        run = 4;
                        while (run + 4 <= maxRun &&
                               idxUb.GetValue(i + run) == id0 + run &&
                               idxUb.GetValue(i + run + 1) == id0 + run + 1 &&
                               idxUb.GetValue(i + run + 2) == id0 + run + 2 &&
                               idxUb.GetValue(i + run + 3) == id0 + run + 3) {
                            run += 4;
                        }
                    }
                    while (run < maxRun && idxUb.GetValue(i + run) == id0 + run) {
                        ++run;
                    }
                    DataCopyExtParams cpRun{static_cast<uint16_t>(run), kTokenBytes, 0, 0, 0};
                    DataCopyPad(rawBase[bufOff + batchCnt * kUbRowBytes], kvGmAll[gmOff0], cpRun, pad16);
                    batchCnt += run;
                    i += run;
                    continue;
                }
                // Non-contiguous rand1: reuse already-read id1 for 2-slot strided DataCopyPad!
                if (likely(id1 >= 0 && static_cast<int64_t>(id1) < lim)) {
                    const int32_t pp1 = LookupPhysPageFast(id1 >> 7, fullBtInUb);
                    if (likely(pp1 >= 0)) {
                        const uint64_t gmOff1 = static_cast<uint64_t>(pp1) * kPageBytes +
                                                static_cast<uint64_t>(id1 & 127) * static_cast<uint64_t>(kTokenBytes);
                        if (likely(gmOff0 != gmOff1)) {
                            const uint64_t lo = (gmOff0 < gmOff1) ? gmOff0 : gmOff1;
                            const uint64_t hi = (gmOff0 < gmOff1) ? gmOff1 : gmOff0;
                            const uint64_t gap = hi - lo - static_cast<uint64_t>(kTokenBytes);
                            if (likely(gap <= 0x7FFFFFFFULL)) {
                                DataCopyExtParams cp2{2, kTokenBytes, static_cast<uint32_t>(gap), 0, 0};
                                DataCopyPad(rawBase[bufOff + batchCnt * kUbRowBytes], kvGmAll[lo], cp2, pad16);
                                batchCnt += 2;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
            }

            DataCopyExtParams cp1{1, kTokenBytes, 0, 0, 0};
            DataCopyPad(rawBase[bufOff + batchCnt * kUbRowBytes], kvGmAll[gmOff0], cp1, pad16);
            batchCnt += 1;
            i += 1;
        }

        if (batchCnt > 0) {
            SetFlag<HardEvent::MTE2_V>(rawEv);
        } else {
            SetFlag<HardEvent::V_MTE2>(rawEv);
        }
        return batchCnt;
    }

    __aicore__ inline void DequantAndStoreBatch(
        int32_t bufIdx,
        int32_t dealRow,
        int32_t dstRow,
        uint32_t slot4)
    {
        const event_t rawEv = (bufIdx == 0) ? kEvRaw0 : kEvRaw1;
        WaitFlag<HardEvent::MTE2_V>(rawEv);

        LocalTensor<int8_t> rawBase = rawKvTBuf.Get<int8_t>();
        LocalTensor<int8_t> srcTensor = rawBase[bufIdx * (kBatchMaxRows * kUbRowBytes)];
        LocalTensor<half> kvFp16 = fp16TBuf.Get<half>();
        LocalTensor<float> kvFp32 = fp32TBuf.Get<float>();
        LocalTensor<float> antiScale = scaleTBuf.Get<float>();
        LocalTensor<float> tmpScale = antiScale[1280];
        LocalTensor<bfloat16_t> nzUb = nzOutTBuf.Get<bfloat16_t>();

        if (dealRow == 1) {
            Cast(kvFp16, srcTensor, RoundMode::CAST_NONE, 128, 4, {1, 1, 8, 4});
        } else {
            const uint8_t rep = static_cast<uint8_t>(dealRow);
            Cast(kvFp16[0],   srcTensor[0],   RoundMode::CAST_NONE, 128, rep, {1, 1, 32, 17});
            Cast(kvFp16[128], srcTensor[128], RoundMode::CAST_NONE, 128, rep, {1, 1, 32, 17});
            Cast(kvFp16[256], srcTensor[256], RoundMode::CAST_NONE, 128, rep, {1, 1, 32, 17});
            Cast(kvFp16[384], srcTensor[384], RoundMode::CAST_NONE, 128, rep, {1, 1, 32, 17});
        }

        LocalTensor<float> oriScale = srcTensor[512].ReinterpretCast<float>();
        if (dealRow == 1) {
            PipeBarrier<PIPE_V>();
            Brcb(antiScale, oriScale, 1, {1, 4});
        } else {
            DataCopyParams cpS;
            cpS.blockCount = static_cast<uint16_t>(dealRow);
            cpS.blockLen = 1;
            cpS.dstStride = 0;
            cpS.srcStride = 16;
            DataCopy(tmpScale, oriScale, cpS);
            PipeBarrier<PIPE_V>();
            Brcb(antiScale, tmpScale, static_cast<uint8_t>(dealRow), {1, 4});
        }
        SetFlag<HardEvent::V_MTE2>(rawEv);
        PipeBarrier<PIPE_V>();

        const uint16_t nzRowStride = static_cast<uint16_t>(dealRow | 1);
        UnaryRepeatParams pNz;
        pNz.dstBlkStride = nzRowStride;
        pNz.srcBlkStride = 1;
        pNz.dstRepStride = 1;
        pNz.srcRepStride = 64;

        const int32_t loops16 = (dealRow + 15) / 16;
        for (int32_t i = 0; i < loops16; ++i) {
            const int32_t curRows = (i + 1 == loops16) ? (dealRow - i * 16) : 16;
            const int32_t rowBase = i * 16;

            Cast(kvFp32, kvFp16[rowBase * kD], RoundMode::CAST_NONE, static_cast<uint32_t>(curRows * kD));
            PipeBarrier<PIPE_V>();

            Mul(kvFp32[0],  kvFp32[0],  antiScale[rowBase * 32], 64, static_cast<uint8_t>(4 * curRows), {1, 1, 0, 16, 16, 1});
            Mul(kvFp32[64], kvFp32[64], antiScale[rowBase * 32], 64, static_cast<uint8_t>(4 * curRows), {1, 1, 0, 16, 16, 1});
            PipeBarrier<PIPE_V>();

            if (i == 0) {
                WaitNzMte3();
            }
            const uint8_t rep16 = static_cast<uint8_t>(curRows);
            for (int32_t c = 0; c < 8; ++c) {
                Cast(nzUb[(c * 4 * static_cast<int32_t>(nzRowStride) + rowBase) * 16],
                     kvFp32[c * 64],
                     RoundMode::CAST_RINT,
                     64, rep16, pNz);
            }
            PipeBarrier<PIPE_V>();
        }

        sync_ev<HardEvent::V_MTE3>(kEvNzMte3);
        DataCopyParams cpOut;
        cpOut.blockCount = 32;
        cpOut.blockLen = static_cast<uint16_t>(dealRow);
        cpOut.srcStride = static_cast<uint16_t>(nzRowStride - dealRow);
        cpOut.dstStride = static_cast<uint16_t>(kS2Tile - dealRow);
        const uint64_t gmOff = static_cast<uint64_t>(slot4) * kS2Tile * kD +
                               static_cast<uint64_t>(dstRow) * 16ULL;
        DataCopy(kvMergeGm[gmOff], nzUb, cpOut);
        SetFlag<HardEvent::MTE3_V>(kEvNzMte3);
        nzMte3InFlight = true;
    }

    __aicore__ inline void MergeKv(const TileInfo& tile)
    {
        ResolveRow(tile.row);

        const int32_t subStart = (subIdx == 0) ? 0 : tile.half0;
        const int32_t subEnd = (subIdx == 0) ? tile.half0 : tile.tileLen;
        const int32_t subLen = subEnd - subStart;
        const uint32_t slot4 = tile.loopIdx % kMergeSlots;

        // Match stock KvQuantSparseFlashAttentionVllmMla::GetSparseActualSeqLen:
        // clamp scanned sparse columns to min(kCols, cachedCausalLimit) per row!
        int32_t effSubLen = 0;
        if (cachedRowActive && subLen > 0) {
            const int64_t remColLim = cachedCausalLimit - static_cast<int64_t>(tile.colStart + subStart);
            if (remColLim > 0) {
                effSubLen = (remColLim < static_cast<int64_t>(subLen))
                                ? static_cast<int32_t>(remColLim)
                                : subLen;
            }
        }

        int32_t validCnt = 0;

        if (effSubLen > 0) {
            const uint64_t idxByteOff = (static_cast<uint64_t>(tile.row) * static_cast<uint64_t>(idxStride0) +
                                         static_cast<uint64_t>(tile.colStart + subStart)) * 4ULL;
            GlobalTensor<uint8_t> gIdx;
            gIdx.SetGlobalBuffer(idxRawPtr + idxByteOff);
            DataCopyExtParams cpIdx{1, static_cast<uint32_t>(effSubLen) * 4U, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padIdx{false, 0, 0, 0};
            sync_ev<HardEvent::S_MTE2>(kEvMeta);
            DataCopyPad(idxRaw[0], gIdx, cpIdx, padIdx);
            sync_ev<HardEvent::MTE2_S>(kEvMeta);

            if (cachedBtBatch != cachedRowBatch) {
                LoadBtWindow(cachedRowBatch, 0);
            }
            const bool fullBtInUb = (tableCols <= kBtWinPages) && (cachedBtBatch == cachedRowBatch) &&
                                    (cachedBtWinStart == 0) && (cachedBtWinLen == tableCols);

            LocalTensor<int8_t> rawBase = rawKvTBuf.Get<int8_t>();
            SetFlag<HardEvent::V_MTE2>(kEvRaw0);
            SetFlag<HardEvent::V_MTE2>(kEvRaw1);

            int32_t i = 0;
            int32_t curBuf = 0;
            int32_t dstRowCursor = subStart;
            int32_t curCnt = FillRawBatchMte2(curBuf, i, effSubLen, fullBtInUb, rawBase);
            int32_t curDst = dstRowCursor;
            dstRowCursor += curCnt;
            validCnt += curCnt;

            while (curCnt > 0) {
                int32_t nextBuf = curBuf ^ 1;
                int32_t nextCnt = 0;
                int32_t nextDst = dstRowCursor;
                if (i < effSubLen) {
                    nextCnt = FillRawBatchMte2(nextBuf, i, effSubLen, fullBtInUb, rawBase);
                    dstRowCursor += nextCnt;
                    validCnt += nextCnt;
                }
                DequantAndStoreBatch(curBuf, curCnt, curDst, slot4);
                curBuf = nextBuf;
                curCnt = nextCnt;
                curDst = nextDst;
            }

            WaitFlag<HardEvent::V_MTE2>(kEvRaw0);
            WaitFlag<HardEvent::V_MTE2>(kEvRaw1);
        }

        if (unlikely(validCnt < subLen)) {
            WaitNzMte3();
            const int32_t remZero = subLen - validCnt;
            const int32_t zChunk = (remZero < kBatchMaxRows) ? remZero : kBatchMaxRows;
            LocalTensor<bfloat16_t> nzUb = nzOutTBuf.Get<bfloat16_t>();
            Duplicate(nzUb, static_cast<bfloat16_t>(0.0f), static_cast<uint32_t>(zChunk * kD));
            sync_ev<HardEvent::V_MTE3>(kEvNzMte3);

            int32_t zOff = subStart + validCnt;
            int32_t left = remZero;
            while (left > 0) {
                int32_t cur = (left < kBatchMaxRows) ? left : kBatchMaxRows;
                DataCopyParams cpZ;
                cpZ.blockCount = 32;
                cpZ.blockLen = static_cast<uint16_t>(cur);
                cpZ.srcStride = 0;
                cpZ.dstStride = static_cast<uint16_t>(kS2Tile - cur);
                DataCopy(kvMergeGm[static_cast<uint64_t>(slot4) * kS2Tile * kD +
                                   static_cast<uint64_t>(zOff) * 16ULL],
                         nzUb, cpZ);
                zOff += cur;
                left -= cur;
            }
            SetFlag<HardEvent::MTE3_V>(kEvNzMte3);
            nzMte3InFlight = true;
        }

        WaitValidMte3();
        validWriteUb.SetValue(0, validCnt);
        sync_ev<HardEvent::S_MTE3>(kEvValidMte3);
        DataCopy(kvValidGm[slot4 * 16U + static_cast<uint32_t>(subIdx) * 8U], validWriteUb, 8);
        SetFlag<HardEvent::MTE3_S>(kEvValidMte3);
        validMte3InFlight = true;
    }

    __aicore__ inline void MaskColsNegInf(
        LocalTensor<float>& mm1Ub,
        int32_t colAlign,
        int32_t lo,
        int32_t hi)
    {
        if (lo >= hi) return;
        int32_t lo8 = (lo + 7) / 8 * 8;
        int32_t hi8 = hi / 8 * 8;

        bool touchedScalar = false;
        if (lo < lo8) {
            int32_t endPre = (hi < lo8) ? hi : lo8;
            sync_ev<HardEvent::V_S>(kEvMeta);
            for (int32_t r = 0; r < kHalfG; ++r) {
                for (int32_t c = lo; c < endPre; ++c) {
                    mm1Ub.SetValue(r * colAlign + c, kSoftmaxMinNum);
                }
            }
            touchedScalar = true;
        }
        if (hi > hi8 && hi8 >= lo) {
            if (!touchedScalar) sync_ev<HardEvent::V_S>(kEvMeta);
            int32_t startPost = (lo > hi8) ? lo : hi8;
            for (int32_t r = 0; r < kHalfG; ++r) {
                for (int32_t c = startPost; c < hi; ++c) {
                    mm1Ub.SetValue(r * colAlign + c, kSoftmaxMinNum);
                }
            }
            touchedScalar = true;
        }
        if (touchedScalar) sync_ev<HardEvent::S_V>(kEvMeta);
        if (lo8 < hi8) {
            const uint32_t midLen = static_cast<uint32_t>(hi8 - lo8);
            for (int32_t r = 0; r < kHalfG; ++r) {
                Duplicate(mm1Ub[r * colAlign + lo8], kSoftmaxMinNum, midLen);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RowReduceMax8(
        LocalTensor<float>& dst8,
        LocalTensor<float>& src,
        LocalTensor<float>& tmp,
        int32_t colAlign)
    {
        LocalTensor<float> t256 = tmp[0];
        LocalTensor<float> t128 = tmp[2048];
        LocalTensor<float> t64  = tmp[3072];
        if (colAlign == 512) {
            for (int32_t c = 0; c < 4; ++c) {
                Max(t256[c * 64], src[c * 64], src[256 + c * 64], 64, 8, {1, 1, 1, 32, 64, 64});
            }
            PipeBarrier<PIPE_V>();
            Max(t128[0],  t256[0],  t256[128], 64, 8, {1, 1, 1, 16, 32, 32});
            Max(t128[64], t256[64], t256[192], 64, 8, {1, 1, 1, 16, 32, 32});
            PipeBarrier<PIPE_V>();
            Max(t64[0], t128[0], t128[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float>(dst8, t64, 64, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else if (colAlign == 256) {
            Max(t128[0],  src[0],  src[128], 64, 8, {1, 1, 1, 16, 32, 32});
            Max(t128[64], src[64], src[192], 64, 8, {1, 1, 1, 16, 32, 32});
            PipeBarrier<PIPE_V>();
            Max(t64[0], t128[0], t128[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float>(dst8, t64, 64, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else if (colAlign == 128) {
            Max(t64[0], src[0], src[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float>(dst8, t64, 64, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else if (colAlign == 64) {
            WholeReduceMax<float>(dst8, src, 64, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else if (colAlign == 32) {
            WholeReduceMax<float>(dst8, src, 32, 8, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            const uint8_t rowRepStride = static_cast<uint8_t>(colAlign / 8);
            Duplicate(t64, kSoftmaxMinNum, 512);
            PipeBarrier<PIPE_V>();
            for (int32_t c = 0; c < colAlign; c += 64) {
                const int32_t rem = colAlign - c;
                const uint64_t m = (rem >= 64) ? 64ULL : static_cast<uint64_t>(rem);
                Max(t64[0], t64[0], src[c], m, 8, {1, 1, 1, 8, 8, rowRepStride});
                PipeBarrier<PIPE_V>();
            }
            WholeReduceMax<float>(dst8, t64, 64, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }

    __aicore__ inline void RowReduceSum8(
        LocalTensor<float>& dst8,
        LocalTensor<float>& src,
        LocalTensor<float>& tmp,
        int32_t colAlign)
    {
        LocalTensor<float> t256 = tmp[0];
        LocalTensor<float> t128 = tmp[2048];
        LocalTensor<float> t64  = tmp[3072];
        if (colAlign == 512) {
            for (int32_t c = 0; c < 4; ++c) {
                Add(t256[c * 64], src[c * 64], src[256 + c * 64], 64, 8, {1, 1, 1, 32, 64, 64});
            }
            PipeBarrier<PIPE_V>();
            Add(t128[0],  t256[0],  t256[128], 64, 8, {1, 1, 1, 16, 32, 32});
            Add(t128[64], t256[64], t256[192], 64, 8, {1, 1, 1, 16, 32, 32});
            PipeBarrier<PIPE_V>();
            Add(t64[0], t128[0], t128[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(dst8, t64, 64, 8, 1, 1, 8);
        } else if (colAlign == 256) {
            Add(t128[0],  src[0],  src[128], 64, 8, {1, 1, 1, 16, 32, 32});
            Add(t128[64], src[64], src[192], 64, 8, {1, 1, 1, 16, 32, 32});
            PipeBarrier<PIPE_V>();
            Add(t64[0], t128[0], t128[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(dst8, t64, 64, 8, 1, 1, 8);
        } else if (colAlign == 128) {
            Add(t64[0], src[0], src[64], 64, 8, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(dst8, t64, 64, 8, 1, 1, 8);
        } else if (colAlign == 64) {
            WholeReduceSum<float>(dst8, src, 64, 8, 1, 1, 8);
        } else if (colAlign == 32) {
            WholeReduceSum<float>(dst8, src, 32, 8, 1, 1, 4);
        } else {
            const uint8_t rowRepStride = static_cast<uint8_t>(colAlign / 8);
            Duplicate(t64, 0.0f, 512);
            PipeBarrier<PIPE_V>();
            for (int32_t c = 0; c < colAlign; c += 64) {
                const int32_t rem = colAlign - c;
                const uint64_t m = (rem >= 64) ? 64ULL : static_cast<uint64_t>(rem);
                Add(t64[0], t64[0], src[c], m, 8, {1, 1, 1, 8, 8, rowRepStride});
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum<float>(dst8, t64, 64, 8, 1, 1, 8);
        }
    }

    __aicore__ inline void ProcessVec1(const TileInfo& tile)
    {
        const uint32_t slot2 = tile.loopIdx % 2U;
        const uint32_t slot4 = tile.loopIdx % kMergeSlots;
        const int32_t colAlign = tile.colAlign;
        const uint32_t elems = static_cast<uint32_t>(kHalfG * colAlign);

        if (tile.isFirstOfSeg) {
            v1SegHasValid = false;
        }

        sync_ev<HardEvent::V_MTE2>(kEvMm1);
        sync_ev<HardEvent::S_MTE2>(kEvMeta);

        LocalTensor<float> mm1Ub = fp32TBuf.Get<float>();
        DataCopy(validReadUb, kvValidGm[slot4 * 16U], 16);
        SetFlag<HardEvent::MTE2_S>(kEvMeta);
        DataCopy(mm1Ub, mm1ResGm[static_cast<uint64_t>(slot2) * kG * kS2Tile +
                                 static_cast<uint64_t>(headBase) * colAlign],
                 elems);
        SetFlag<HardEvent::MTE2_V>(kEvMm1);
        WaitFlag<HardEvent::MTE2_S>(kEvMeta);
        const int32_t valid0 = validReadUb.GetValue(0);
        const int32_t valid1 = validReadUb.GetValue(8);
        WaitFlag<HardEvent::MTE2_V>(kEvMm1);

        if (unlikely(valid0 == 0 && valid1 == 0)) {
            tileHasValid[slot2] = false;
            tileIsFirstValid[slot2] = false;
            if (tile.isLastOfSeg) {
                segHadAnyValid[slot2] = v1SegHasValid;
                if (v1SegHasValid) {
                    DataCopy(mFinalRing[slot2], mRunUb, 8);
                    DataCopy(lFinalRing[slot2], lRunUb, 8);
                    PipeBarrier<PIPE_V>();
                }
            }
            WaitNzMte3();
            LocalTensor<bfloat16_t> pUb = nzOutTBuf.Get<bfloat16_t>();
            Duplicate(pUb, static_cast<bfloat16_t>(0.0f), elems);
            sync_ev<HardEvent::V_MTE3>(kEvNzMte3);
            DataCopy(vec1ResGm[static_cast<uint64_t>(slot2) * kG * kS2Tile +
                               static_cast<uint64_t>(headBase) * colAlign],
                     pUb, elems);
            SetFlag<HardEvent::MTE3_V>(kEvNzMte3);
            nzMte3InFlight = true;
            return;
        }

        Muls(mm1Ub, mm1Ub, scaleValue, elems);
        PipeBarrier<PIPE_V>();

        if (unlikely(valid0 < tile.half0)) {
            MaskColsNegInf(mm1Ub, colAlign, valid0, tile.half0);
        }
        const int32_t validEnd1 = tile.half0 + valid1;
        if (unlikely(validEnd1 < colAlign)) {
            MaskColsNegInf(mm1Ub, colAlign, validEnd1, colAlign);
        }

        LocalTensor<float> smTmp = fp16TBuf.Get<float>();
        RowReduceMax8(mCurUb, mm1Ub, smTmp, colAlign);
        PipeBarrier<PIPE_V>();

        const bool wasFirst = !v1SegHasValid;
        if (wasFirst) {
            DataCopy(mRunUb, mCurUb, 8);
        } else {
            Max(smTmp, mRunUb, mCurUb, 8);
            PipeBarrier<PIPE_V>();
            Sub(expRing[slot2], mRunUb, smTmp, 8);
            PipeBarrier<PIPE_V>();
            DataCopy(mRunUb, smTmp, 8);
            PipeBarrier<PIPE_V>();
            Exp(expRing[slot2], expRing[slot2], 8);
        }
        PipeBarrier<PIPE_V>();

        Brcb(brcbUb, mRunUb, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        if (colAlign == 32) {
            for (int32_t r = 0; r < kHalfG; ++r) {
                Sub(mm1Ub[r * 32], mm1Ub[r * 32], brcbUb[r * 8], 32, 1, {1, 1, 0, 4, 4, 0});
            }
        } else {
            const uint8_t nRep64 = static_cast<uint8_t>(colAlign / 64);
            const bool hasTail32 = ((colAlign & 63) != 0);
            for (int32_t r = 0; r < kHalfG; ++r) {
                Sub(mm1Ub[r * colAlign], mm1Ub[r * colAlign], brcbUb[r * 8], 64, nRep64, {1, 1, 0, 8, 8, 0});
                if (unlikely(hasTail32)) {
                    const int32_t tOff = static_cast<int32_t>(nRep64) * 64;
                    Sub(mm1Ub[r * colAlign + tOff], mm1Ub[r * colAlign + tOff], brcbUb[r * 8], 32, 1, {1, 1, 0, 4, 4, 0});
                }
            }
        }
        PipeBarrier<PIPE_V>();

        Exp(mm1Ub, mm1Ub, elems);
        PipeBarrier<PIPE_V>();

        RowReduceSum8(lCurUb, mm1Ub, smTmp, colAlign);
        PipeBarrier<PIPE_V>();

        if (wasFirst) {
            DataCopy(lRunUb, lCurUb, 8);
        } else {
            Mul(lRunUb, lRunUb, expRing[slot2], 8);
            PipeBarrier<PIPE_V>();
            Add(lRunUb, lRunUb, lCurUb, 8);
        }
        v1SegHasValid = true;
        tileHasValid[slot2] = true;
        tileIsFirstValid[slot2] = wasFirst;
        if (tile.isLastOfSeg) {
            PipeBarrier<PIPE_V>();
            segHadAnyValid[slot2] = true;
            DataCopy(mFinalRing[slot2], mRunUb, 8);
            DataCopy(lFinalRing[slot2], lRunUb, 8);
            PipeBarrier<PIPE_V>();
        }

        WaitNzMte3();
        LocalTensor<bfloat16_t> pUb = nzOutTBuf.Get<bfloat16_t>();
        Cast(pUb, mm1Ub, RoundMode::CAST_ROUND, elems);
        sync_ev<HardEvent::V_MTE2>(kEvMm1);
        sync_ev<HardEvent::V_MTE3>(kEvNzMte3);
        DataCopy(vec1ResGm[static_cast<uint64_t>(slot2) * kG * kS2Tile +
                           static_cast<uint64_t>(headBase) * colAlign],
                 pUb, elems);
        SetFlag<HardEvent::MTE3_V>(kEvNzMte3);
        nzMte3InFlight = true;
    }

    __aicore__ inline void ProcessVec2(const TileInfo& tile)
    {
        const uint32_t slot2 = tile.loopIdx % 2U;
        const uint32_t elems = static_cast<uint32_t>(kHalfG * kD);

        if (tileHasValid[slot2]) {
            sync_ev<HardEvent::V_MTE2>(kEvMm2);
            LocalTensor<float> mm2Ub = fp32TBuf.Get<float>()[4096];
            DataCopy(mm2Ub, mm2ResGm[static_cast<uint64_t>(slot2) * kG * kD +
                                     static_cast<uint64_t>(headBase) * kD],
                     elems);
            sync_ev<HardEvent::MTE2_V>(kEvMm2);

            if (tileIsFirstValid[slot2]) {
                DataCopy(oAccUb, mm2Ub, elems);
            } else {
                Brcb(brcbUb, expRing[slot2], 1, {1, 8});
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams pMul;
                pMul.dstBlkStride = 1;
                pMul.src0BlkStride = 1;
                pMul.src1BlkStride = 0;
                pMul.dstRepStride = 8;
                pMul.src0RepStride = 8;
                pMul.src1RepStride = 0;
                for (int32_t r = 0; r < kHalfG; ++r) {
                    Mul(oAccUb[r * kD], oAccUb[r * kD], brcbUb[r * 8], 64, 8, pMul);
                }
                PipeBarrier<PIPE_V>();
                Add(oAccUb, oAccUb, mm2Ub, elems);
            }
            PipeBarrier<PIPE_V>();
            sync_ev<HardEvent::V_MTE2>(kEvMm2);
        }

        if (!tile.isLastOfSeg) return;

        if (useSplitKV == 0) {
            WaitNzMte3();
            LocalTensor<bfloat16_t> outUb = nzOutTBuf.Get<bfloat16_t>();
            if (segHadAnyValid[slot2]) {
                Div(lCurUb, oneUb, lFinalRing[slot2], 8);
                PipeBarrier<PIPE_V>();
                Brcb(brcbUb, lCurUb, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams pMul;
                pMul.dstBlkStride = 1;
                pMul.src0BlkStride = 1;
                pMul.src1BlkStride = 0;
                pMul.dstRepStride = 8;
                pMul.src0RepStride = 8;
                pMul.src1RepStride = 0;
                for (int32_t r = 0; r < kHalfG; ++r) {
                    Mul(oAccUb[r * kD], oAccUb[r * kD], brcbUb[r * 8], 64, 8, pMul);
                }
                PipeBarrier<PIPE_V>();
                Cast(outUb, oAccUb, RoundMode::CAST_RINT, elems);
            } else {
                Duplicate(outUb, static_cast<bfloat16_t>(0.0f), elems);
            }
            sync_ev<HardEvent::V_MTE3>(kEvNzMte3);
            const uint64_t dstOff = static_cast<uint64_t>(tile.row) * static_cast<uint64_t>(outRowStride) +
                                    static_cast<uint64_t>(headBase) * kD;
            DataCopy(outGm[dstOff], outUb, elems);
            SetFlag<HardEvent::MTE3_V>(kEvNzMte3);
            nzMte3InFlight = true;
        } else {
            const uint64_t pBase = (static_cast<uint64_t>(tile.row) * static_cast<uint64_t>(splitsPerRow) +
                                    static_cast<uint64_t>(tile.splitIdx)) * static_cast<uint64_t>(kPartialFloats);
            if (segHadAnyValid[slot2]) {
                sync_ev<HardEvent::V_MTE3>(kEvPartMte3);
                DataCopy(partialGm[pBase + kPartialMOff + headBase], mFinalRing[slot2], kHalfG);
                DataCopy(partialGm[pBase + kPartialLOff + headBase], lFinalRing[slot2], kHalfG);
                DataCopy(partialGm[pBase + kPartialWOff + static_cast<uint64_t>(headBase) * kD], oAccUb, elems);
            } else {
                Duplicate(oAccUb, 0.0f, elems);
                sync_ev<HardEvent::V_MTE3>(kEvPartMte3);
                DataCopy(partialGm[pBase + kPartialMOff + headBase], negInfUb, kHalfG);
                DataCopy(partialGm[pBase + kPartialLOff + headBase], lDefaultUb, kHalfG);
                DataCopy(partialGm[pBase + kPartialWOff + static_cast<uint64_t>(headBase) * kD], oAccUb, elems);
            }
            // Note: SyncAll<true>() drains PIPE_MTE3 via PipeBarrier<PIPE_ALL>() right after!
        }
    }

    struct ReduceHeadJob {
        uint64_t outOff;
        float invL;
        float aVals[kMaxSplits];
        int32_t validCnt;
        int32_t wBuf;
        bool nonZero;
    };

    __aicore__ inline void ReduceEnsureRowStats(
        int32_t t,
        int32_t ns,
        int32_t& redCachedRow,
        LocalTensor<float>& mlAll,
        LocalTensor<float>& aMat,
        LocalTensor<float>& lScMat,
        LocalTensor<float>& mGlobUb,
        LocalTensor<float>& invLUb)
    {
        if (t == redCachedRow) return;
        redCachedRow = t;
        sync_ev<HardEvent::S_MTE2>(kEvMeta);
        for (int32_t s = 0; s < ns; ++s) {
            const uint64_t pBase = (static_cast<uint64_t>(t) * static_cast<uint64_t>(ns) +
                                    static_cast<uint64_t>(s)) * static_cast<uint64_t>(kPartialFloats);
            DataCopy(mlAll[s * 32], partialGm[pBase], 32);
        }
        sync_ev<HardEvent::MTE2_V>(kEvMeta);

        DataCopy(mGlobUb, mlAll[0], 16);
        PipeBarrier<PIPE_V>();
        for (int32_t s = 1; s < ns; ++s) {
            Max(mGlobUb, mGlobUb, mlAll[s * 32], 16);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t s = 0; s < ns; ++s) {
            Sub(aMat[s * 16], mlAll[s * 32], mGlobUb, 16);
        }
        PipeBarrier<PIPE_V>();
        Exp(aMat, aMat, static_cast<uint32_t>(ns * 16));
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < ns; ++s) {
            Mul(lScMat[s * 16], aMat[s * 16], mlAll[s * 32 + kPartialLOff], 16);
        }
        PipeBarrier<PIPE_V>();

        int32_t lCnt = ns;
        while (lCnt > 1) {
            const int32_t stride = (lCnt + 1) / 2;
            for (int32_t k = 0; k < lCnt - stride; ++k) {
                Add(lScMat[k * 16], lScMat[k * 16], lScMat[(k + stride) * 16], 16);
            }
            lCnt = stride;
            PipeBarrier<PIPE_V>();
        }
        Div(invLUb, oneUb, lScMat[0], 16);
        sync_ev<HardEvent::V_S>(kEvMeta);
    }

    __aicore__ inline void ReduceIssueHeadLoad(
        int32_t task,
        int32_t ns,
        int32_t wBuf,
        int32_t& redCachedRow,
        bool wInFlight[2],
        LocalTensor<float> wPools[2],
        LocalTensor<float>& mlAll,
        LocalTensor<float>& aMat,
        LocalTensor<float>& lScMat,
        LocalTensor<float>& mGlobUb,
        LocalTensor<float>& invLUb,
        ReduceHeadJob& job)
    {
        const int32_t t = task / kG;
        const int32_t h = task % kG;
        ReduceEnsureRowStats(t, ns, redCachedRow, mlAll, aMat, lScMat, mGlobUb, invLUb);
        job.outOff = static_cast<uint64_t>(t) * static_cast<uint64_t>(outRowStride) +
                     static_cast<uint64_t>(h) * static_cast<uint64_t>(kD);
        job.wBuf = wBuf;
        const float lTotal = lScMat.GetValue(h);
        if (unlikely(!(lTotal > 0.0f))) {
            job.nonZero = false;
            job.validCnt = 0;
            job.invL = 0.0f;
            return;
        }
        job.nonZero = true;
        job.invL = invLUb.GetValue(h);
        const event_t wEv = (wBuf == 0) ? kEvMm1 : kEvMm2;
        if (wInFlight[wBuf]) {
            WaitFlag<HardEvent::V_MTE2>(wEv);
            wInFlight[wBuf] = false;
        }
        int32_t vc = 0;
        for (int32_t s = 0; s < ns; ++s) {
            if (mlAll.GetValue(s * 32 + kPartialLOff + h) > 0.0f) {
                const uint64_t wOff = (static_cast<uint64_t>(t) * static_cast<uint64_t>(ns) +
                                       static_cast<uint64_t>(s)) * static_cast<uint64_t>(kPartialFloats) +
                                      kPartialWOff + static_cast<uint64_t>(h) * kD;
                DataCopy(wPools[wBuf][vc * kD], partialGm[wOff], kD);
                job.aVals[vc] = aMat.GetValue(s * 16 + h);
                ++vc;
            }
        }
        job.validCnt = vc;
        if (vc > 0) {
            SetFlag<HardEvent::MTE2_V>(wEv);
        }
    }

    // Vectorized + Double-Buffered Ping-Pong In-Kernel Stage B Reducer!
    __aicore__ inline void ReduceSplitKvInPlace(int32_t vIdx, int32_t numAivs, int32_t T)
    {
        const int32_t totalTasks = T * kG;
        const int32_t taskStart = (vIdx * totalTasks) / numAivs;
        const int32_t taskEnd = ((vIdx + 1) * totalTasks) / numAivs;
        if (taskStart >= taskEnd) {
            return;
        }

        LocalTensor<float> wPools[2] = {rawKvTBuf.Get<float>(), fp32TBuf.Get<float>()};
        LocalTensor<float> metaF = metaTBuf.Get<float>();
        LocalTensor<float> mlAll = metaF[0];
        LocalTensor<float> aMat = metaF[256];
        LocalTensor<float> lScMat = metaF[384];
        LocalTensor<float> mGlobUb = metaF[512];
        LocalTensor<float> invLUb = metaF[528];
        LocalTensor<bfloat16_t> outAll = nzOutTBuf.Get<bfloat16_t>();

        const int32_t ns = splitsPerRow;
        int32_t redCachedRow = -1;
        bool outMte3InFlight[2] = {false, false};
        bool wInFlight[2] = {false, false};
        int32_t outBufIdx = 0;

        ReduceHeadJob curJob{};
        ReduceHeadJob nxtJob{};
        int32_t curW = 0;
        ReduceIssueHeadLoad(taskStart, ns, curW, redCachedRow, wInFlight, wPools,
                            mlAll, aMat, lScMat, mGlobUb, invLUb, curJob);

        for (int32_t task = taskStart; task < taskEnd; ++task) {
            const bool hasNext = (task + 1 < taskEnd);
            const int32_t nxtW = curW ^ 1;
            const bool prefetchedNext = hasNext && (((task + 1) / kG) == (task / kG));
            if (prefetchedNext) {
                ReduceIssueHeadLoad(task + 1, ns, nxtW, redCachedRow, wInFlight, wPools,
                                    mlAll, aMat, lScMat, mGlobUb, invLUb, nxtJob);
            }

            const event_t outEv = (outBufIdx == 0) ? kEvRaw0 : kEvRaw1;
            LocalTensor<bfloat16_t> outBf16Ub = outAll[outBufIdx * kD];

            if (unlikely(!curJob.nonZero || curJob.validCnt == 0)) {
                if (outMte3InFlight[outBufIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(outEv);
                    outMte3InFlight[outBufIdx] = false;
                }
                Duplicate(outBf16Ub, static_cast<bfloat16_t>(0.0f), kD);
                sync_ev<HardEvent::V_MTE3>(outEv);
                DataCopy(outGm[curJob.outOff], outBf16Ub, kD);
                SetFlag<HardEvent::MTE3_V>(outEv);
                outMte3InFlight[outBufIdx] = true;
                outBufIdx ^= 1;
            } else {
                const event_t wEv = (curJob.wBuf == 0) ? kEvMm1 : kEvMm2;
                LocalTensor<float> wPool = wPools[curJob.wBuf];
                WaitFlag<HardEvent::MTE2_V>(wEv);

                if (curJob.validCnt == 1) {
                    Muls(wPool[0], wPool[0], curJob.invL, kD);
                    PipeBarrier<PIPE_V>();
                } else {
                    for (int32_t k = 0; k < curJob.validCnt; ++k) {
                        Muls(wPool[k * kD], wPool[k * kD], curJob.aVals[k], kD);
                    }
                    PipeBarrier<PIPE_V>();
                    int32_t wCnt = curJob.validCnt;
                    while (wCnt > 1) {
                        const int32_t stride = (wCnt + 1) / 2;
                        for (int32_t k = 0; k < wCnt - stride; ++k) {
                            Add(wPool[k * kD], wPool[k * kD], wPool[(k + stride) * kD], kD);
                        }
                        wCnt = stride;
                        PipeBarrier<PIPE_V>();
                    }
                    Muls(wPool[0], wPool[0], curJob.invL, kD);
                    PipeBarrier<PIPE_V>();
                }

                if (outMte3InFlight[outBufIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(outEv);
                    outMte3InFlight[outBufIdx] = false;
                }
                Cast(outBf16Ub, wPool[0], RoundMode::CAST_RINT, kD);
                SetFlag<HardEvent::V_MTE2>(wEv);
                wInFlight[curJob.wBuf] = true;
                sync_ev<HardEvent::V_MTE3>(outEv);
                DataCopy(outGm[curJob.outOff], outBf16Ub, kD);
                SetFlag<HardEvent::MTE3_V>(outEv);
                outMte3InFlight[outBufIdx] = true;
                outBufIdx ^= 1;
            }

            if (hasNext) {
                curW = nxtW;
                if (prefetchedNext) {
                    curJob = nxtJob;
                } else {
                    ReduceIssueHeadLoad(task + 1, ns, curW, redCachedRow, wInFlight, wPools,
                                        mlAll, aMat, lScMat, mGlobUb, invLUb, curJob);
                }
            }
        }

        if (wInFlight[0]) WaitFlag<HardEvent::V_MTE2>(kEvMm1);
        if (wInFlight[1]) WaitFlag<HardEvent::V_MTE2>(kEvMm2);
        if (outMte3InFlight[0]) WaitFlag<HardEvent::MTE3_V>(kEvRaw0);
        if (outMte3InFlight[1]) WaitFlag<HardEvent::MTE3_V>(kEvRaw1);
    }
};

template <int32_t kS2Tile>
__aicore__ inline void run_pipeline_step(
    const TileInfo& curTile,
    TileInfo ring[3],
    uint32_t& gLoop,
    CubeEngine<kS2Tile>& cube,
    VecEngine<kS2Tile>& vec)
{
    ring[gLoop % 3U] = curTile;
    const TileInfo& t0 = ring[gLoop % 3U];
    const TileInfo& t1 = ring[(gLoop + 2U) % 3U];
    const TileInfo& t2 = ring[(gLoop + 1U) % 3U];

    if (t0.valid) {
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(kFlagV0C1);
            cube.ComputeMm1Clean(t0);
            CrossCoreSetFlag<kSyncMode2, PIPE_FIX>(kFlagC1V1);
        } else {
            CrossCoreWaitFlag(kFlagRing);
            vec.MergeKv(t0);
            CrossCoreSetFlag<kSyncMode2, PIPE_MTE3>(kFlagV0C1);
        }
    }
    if (t1.valid) {
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(kFlagC1V1);
            vec.ProcessVec1(t1);
            CrossCoreSetFlag<kSyncMode2, PIPE_MTE3>(kFlagV1C2);
        } else {
            CrossCoreWaitFlag(kFlagV1C2);
            cube.ComputeMm2(t1);
            CrossCoreSetFlag<kSyncMode2, PIPE_FIX>(kFlagC2V2);
            CrossCoreSetFlag<kSyncMode2, PIPE_MTE2>(kFlagRing);
        }
    }
    if (t2.valid) {
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(kFlagC2V2);
            vec.ProcessVec2(t2);
        }
        ring[(gLoop + 1U) % 3U].valid = false;
    }
    ++gLoop;
}

template <int32_t kS2Tile>
__aicore__ inline void run_sfa_tiled(
    GM_ADDR queryGm,
    GM_ADDR kvGm,
    GM_ADDR sparseIdxGm,
    GM_ADDR blockTableGm,
    GM_ADDR actSeqQGm,
    GM_ADDR actSeqKvGm,
    GM_ADDR outGm,
    GM_ADDR partialGm,
    GM_ADDR workspaceGm,
    int32_t T,
    int32_t B,
    int32_t kCols,
    int32_t numPages,
    int32_t tableCols,
    int32_t idxStride0,
    int32_t btStride0,
    int32_t qRowStride,
    int32_t outRowStride,
    int32_t sparseMode,
    int32_t useSplitKV,
    int32_t usedCoreNum,
    int32_t splitsPerRow,
    int32_t granulesPerRow,
    float   scaleValue)
{
    int32_t coreIdx = 0;
    int32_t subIdx = 0;
    int32_t vIdx = 0;
    if ASCEND_IS_AIC {
        coreIdx = static_cast<int32_t>(GetBlockIdx());
    } else {
        vIdx = static_cast<int32_t>(GetBlockIdx());
        coreIdx = vIdx / 2;
        subIdx = vIdx % 2;
    }

    int32_t rowStart = 0;
    int32_t rowEnd = 0;
    int32_t splitIdx = 0;
    int32_t segColStart = 0;
    int32_t segColEnd = kCols;

    if (useSplitKV == 0) {
        rowStart = (coreIdx * T) / usedCoreNum;
        rowEnd = ((coreIdx + 1) * T) / usedCoreNum;
    } else {
        const int32_t r = coreIdx / splitsPerRow;
        splitIdx = coreIdx % splitsPerRow;
        rowStart = r;
        rowEnd = r + 1;
        const int32_t gLo = (splitIdx * granulesPerRow) / splitsPerRow;
        const int32_t gHi = ((splitIdx + 1) * granulesPerRow) / splitsPerRow;
        segColStart = granule_to_col(gLo, granulesPerRow, kCols);
        segColEnd = granule_to_col(gHi, granulesPerRow, kCols);
    }

    TPipe pipe;
    GM_ADDR coreWs = workspaceGm + static_cast<uint64_t>(coreIdx) * WsLayout<kS2Tile>::kCoreStride;

    CubeEngine<kS2Tile> cube;
    VecEngine<kS2Tile> vec;

    if ASCEND_IS_AIC {
        cube.Init(&pipe, queryGm, coreWs, qRowStride);
        CrossCoreSetFlag<kSyncMode2, PIPE_MTE2>(kFlagRing);
        CrossCoreSetFlag<kSyncMode2, PIPE_MTE2>(kFlagRing);
        CrossCoreSetFlag<kSyncMode2, PIPE_MTE2>(kFlagRing);
        CrossCoreSetFlag<kSyncMode2, PIPE_MTE2>(kFlagRing);
    } else {
        vec.Init(&pipe, kvGm, sparseIdxGm, blockTableGm, actSeqQGm, actSeqKvGm,
                 outGm, partialGm, coreWs, subIdx, B, numPages, tableCols,
                 idxStride0, btStride0, outRowStride, sparseMode, useSplitKV,
                 splitsPerRow, scaleValue);
    }

    TileInfo ring[3];
    ring[0].valid = false;
    ring[1].valid = false;
    ring[2].valid = false;

    uint32_t gLoop = 0;
    constexpr int32_t kSubS2Max = kS2Tile / 2;

    for (int32_t r = rowStart; r < rowEnd; ++r) {
        const int32_t colStart = segColStart;
        const int32_t colEnd = segColEnd;
        const int32_t segCols = colEnd - colStart;
        const int32_t numTiles = (segCols + kS2Tile - 1) / kS2Tile;
        for (int32_t ti = 0; ti < numTiles; ++ti) {
            TileInfo cur;
            cur.row = r;
            cur.splitIdx = splitIdx;
            cur.colStart = colStart + ti * kS2Tile;
            int32_t rem = colEnd - cur.colStart;
            cur.tileLen = (rem > kS2Tile) ? kS2Tile : rem;
            cur.colAlign = static_cast<int32_t>(sfa_align_up(static_cast<uint32_t>(cur.tileLen), 32U));
            cur.half0 = (cur.tileLen > kSubS2Max) ? kSubS2Max : cur.tileLen;
            cur.loopIdx = gLoop;
            cur.isFirstOfSeg = (ti == 0);
            cur.isLastOfSeg = (ti + 1 == numTiles);
            cur.valid = true;
            run_pipeline_step<kS2Tile>(cur, ring, gLoop, cube, vec);
        }
    }

    TileInfo emptyTile{};
    emptyTile.valid = false;
    run_pipeline_step<kS2Tile>(emptyTile, ring, gLoop, cube, vec);
    run_pipeline_step<kS2Tile>(emptyTile, ring, gLoop, cube, vec);

    if ASCEND_IS_AIC {
        cube.Finalize();
    } else {
        CrossCoreWaitFlag(kFlagRing);
        CrossCoreWaitFlag(kFlagRing);
        CrossCoreWaitFlag(kFlagRing);
        CrossCoreWaitFlag(kFlagRing);
        vec.FinalizeMain();
    }

    if ASCEND_IS_AIV {
        if (useSplitKV != 0) {
            SyncAll<true>();
            vec.ReduceSplitKvInPlace(vIdx, 2 * usedCoreNum, T);
        }
    }
}

}  // namespace

// Emit batch-scheduling TLV (tag=0x0012, len=4, val=1, identical to __schedmode__(1) on dav-c220)
// directly into the final device ELF .ascend.meta.* sections so SyncAll<true>() is always scheduled
// in batch mode across concurrent streams (auto_gen wrapper strips __global__ from the inner function).
struct SfaBatchSchedModeMeta {
    uint16_t type;
    uint16_t len;
    uint32_t schedMode;
};
#if defined(__DAV_C220_CUBE__)
static const SfaBatchSchedModeMeta glm53_sfa_nope512_schedmode_aic
    __attribute__((used, aligned(4), section(".ascend.meta.glm5next_sfa_nope512_main_kernel_0_mix_aic"))) = {
        0x0012U, static_cast<uint16_t>(sizeof(uint32_t)), 1U};
#endif
#if defined(__DAV_C220_VEC__)
static const SfaBatchSchedModeMeta glm53_sfa_nope512_schedmode_aiv
    __attribute__((used, aligned(4), section(".ascend.meta.glm5next_sfa_nope512_main_kernel_0_mix_aiv"))) = {
        0x0012U, static_cast<uint16_t>(sizeof(uint32_t)), 1U};
#endif

extern "C" __global__ __aicore__ void glm5next_sfa_nope512_main_kernel(
    GM_ADDR queryGm,
    GM_ADDR kvGm,
    GM_ADDR sparseIdxGm,
    GM_ADDR blockTableGm,
    GM_ADDR actSeqQGm,
    GM_ADDR actSeqKvGm,
    GM_ADDR outGm,
    GM_ADDR partialGm,
    GM_ADDR workspaceGm,
    int32_t T,
    int32_t B,
    int32_t kCols,
    int32_t numPages,
    int32_t tableCols,
    int32_t idxStride0,
    int32_t btStride0,
    int32_t qRowStride,
    int32_t outRowStride,
    int32_t sparseMode,
    int32_t useSplitKV,
    int32_t usedCoreNum,
    int32_t splitsPerRow,
    int32_t granulesPerRow,
    int32_t s2Tile,
    float   scaleValue)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    if (s2Tile == 256) {
        run_sfa_tiled<256>(queryGm, kvGm, sparseIdxGm, blockTableGm, actSeqQGm, actSeqKvGm,
                           outGm, partialGm, workspaceGm, T, B, kCols, numPages, tableCols,
                           idxStride0, btStride0, qRowStride, outRowStride, sparseMode,
                           useSplitKV, usedCoreNum, splitsPerRow, granulesPerRow, scaleValue);
    } else {
        run_sfa_tiled<512>(queryGm, kvGm, sparseIdxGm, blockTableGm, actSeqQGm, actSeqKvGm,
                           outGm, partialGm, workspaceGm, T, B, kCols, numPages, tableCols,
                           idxStride0, btStride0, qRowStride, outRowStride, sparseMode,
                           useSplitKV, usedCoreNum, splitsPerRow, granulesPerRow, scaleValue);
    }
}

namespace glm53_sfa_nope512_stub_anchor {
void anchor_main_launch(
    uint32_t blockDim, void* stream,
    void* q, void* kv, void* idx, void* bt, void* aq, void* akv,
    void* out, void* part, void* ws,
    int32_t T, int32_t B, int32_t kCols, int32_t nPages, int32_t tCols,
    int32_t iS, int32_t bS, int32_t qS, int32_t oS, int32_t sM,
    int32_t uSK, int32_t uCN, int32_t sPR, int32_t gPR, int32_t s2T, float sc)
{
    glm5next_sfa_nope512_main_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(kv),
        reinterpret_cast<uint8_t*>(idx), reinterpret_cast<uint8_t*>(bt),
        reinterpret_cast<uint8_t*>(aq), reinterpret_cast<uint8_t*>(akv),
        reinterpret_cast<uint8_t*>(out), reinterpret_cast<uint8_t*>(part),
        reinterpret_cast<uint8_t*>(ws),
        T, B, kCols, nPages, tCols, iS, bS, qS, oS, sM, uSK, uCN, sPR, gPR, s2T, sc);
}
}  // namespace glm53_sfa_nope512_stub_anchor
