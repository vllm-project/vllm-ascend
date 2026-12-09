// SPDX-License-Identifier: Apache-2.0
#include "packed_conv1d_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

using namespace kda_packed_conv;

constexpr int32_t CONV_WIDTH = 4;
constexpr int32_t HIST_LEN = 3;
#if __NPU_ARCH__ == 2201
constexpr uint32_t UB_BYTES_CONV = 160u * 1024u;
constexpr int32_t kFloatScratch = 36 * 1024;  // BF16 element offset (72 KiB)
constexpr int32_t kBetaUbBase = 72 * 1024;    // 144 KiB
#else
constexpr uint32_t UB_BYTES_CONV = 224u * 1024u;
constexpr int32_t kBetaUbBase = 104 * 1024;   // 208 KiB
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using namespace AscendC::MicroAPI;

constexpr uint16_t REGBASE_VL = VECTOR_REG_WIDTH / sizeof(float);
constexpr CastTrait CAST_B16_TO_B32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait CAST_B32_TO_B16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <int32_t kFixedLen, bool kUseSilu>
__aicore__ inline void ComputeConv1dSiluRegbase(
    __ubuf__ bfloat16_t* seqAddr,
    __ubuf__ bfloat16_t* wAddr,
    __ubuf__ bfloat16_t* outAddr,
    int32_t curDim,
    int32_t ubStride,
    int32_t runtimeLen)
{
    const int32_t len = (kFixedLen > 0) ? kFixedLen : runtimeLen;
    const uint16_t colLoopTimes = static_cast<uint16_t>((curDim + REGBASE_VL - 1) / REGBASE_VL);

    __VEC_SCOPE__
    {
        RegTensor<bfloat16_t> rawT0, rawT1;
        RegTensor<float> w0, w1, w2, w3;
        RegTensor<float> s0, s1, s2, x0, x1;
        RegTensor<float> acc0, acc1, tmp0, tmp1;
        MaskReg preg;
        uint32_t remCount = static_cast<uint32_t>(curDim);

        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            preg = UpdateMask<float>(remCount);
            const uint32_t colOff = static_cast<uint32_t>(j) * REGBASE_VL;

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, wAddr + 0 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, wAddr + 1 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w0, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w1, rawT1, preg);

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, wAddr + 2 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, wAddr + 3 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w2, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(w3, rawT1, preg);

            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + 0 * ubStride + colOff);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, seqAddr + 1 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s0, rawT0, preg);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s1, rawT1, preg);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + 2 * ubStride + colOff);
            Cast<float, bfloat16_t, CAST_B16_TO_B32>(s2, rawT0, preg);

            if constexpr (kFixedLen == 8 || kFixedLen == 4) {
#define PACKED_CONV_STEP2(a0, a1, a2, a3, a4, tIdx)                                                                    \
    do {                                                                                                               \
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + (3 + (tIdx)) * ubStride + colOff);           \
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT1, seqAddr + (4 + (tIdx)) * ubStride + colOff);           \
        Cast<float, bfloat16_t, CAST_B16_TO_B32>((a3), rawT0, preg);                                                   \
        Cast<float, bfloat16_t, CAST_B16_TO_B32>((a4), rawT1, preg);                                                   \
        Mul(acc0, (a0), w0, preg);                                                                                     \
        Mul(acc1, (a1), w0, preg);                                                                                     \
        MulAddDst(acc0, (a1), w1, preg);                                                                               \
        MulAddDst(acc1, (a2), w1, preg);                                                                               \
        MulAddDst(acc0, (a2), w2, preg);                                                                               \
        MulAddDst(acc1, (a3), w2, preg);                                                                               \
        MulAddDst(acc0, (a3), w3, preg);                                                                               \
        MulAddDst(acc1, (a4), w3, preg);                                                                               \
        if constexpr (kUseSilu) {                                                                                      \
            Neg(tmp0, acc0, preg);                                                                                     \
            Neg(tmp1, acc1, preg);                                                                                     \
            Exp(tmp0, tmp0, preg);                                                                                     \
            Exp(tmp1, tmp1, preg);                                                                                     \
            Adds(tmp0, tmp0, 1.0f, preg);                                                                              \
            Adds(tmp1, tmp1, 1.0f, preg);                                                                              \
            Div(acc0, acc0, tmp0, preg);                                                                               \
            Div(acc1, acc1, tmp1, preg);                                                                               \
        }                                                                                                              \
        Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT0, acc0, preg);                                                   \
        Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT1, acc1, preg);                                                   \
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + (tIdx) * ubStride + colOff, rawT0, preg);           \
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + ((tIdx) + 1) * ubStride + colOff, rawT1, preg);     \
    } while (0)
                PACKED_CONV_STEP2(s0, s1, s2, x0, x1, 0);
                PACKED_CONV_STEP2(s2, x0, x1, s0, s1, 2);
                if constexpr (kFixedLen == 8) {
                    PACKED_CONV_STEP2(x1, s0, s1, s2, x0, 4);
                    PACKED_CONV_STEP2(s1, s2, x0, x1, s0, 6);
                }
#undef PACKED_CONV_STEP2
            } else {
                for (uint16_t t = 0; t < static_cast<uint16_t>(len); ++t) {
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rawT0, seqAddr + (3 + t) * ubStride + colOff);
                    Cast<float, bfloat16_t, CAST_B16_TO_B32>(x0, rawT0, preg);
                    Mul(acc0, s0, w0, preg);
                    MulAddDst(acc0, s1, w1, preg);
                    MulAddDst(acc0, s2, w2, preg);
                    MulAddDst(acc0, x0, w3, preg);
                    if constexpr (kUseSilu) {
                        Neg(tmp0, acc0, preg);
                        Exp(tmp0, tmp0, preg);
                        Adds(tmp0, tmp0, 1.0f, preg);
                        Div(acc0, acc0, tmp0, preg);
                    }
                    Cast<bfloat16_t, float, CAST_B32_TO_B16>(rawT0, acc0, preg);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + t * ubStride + colOff, rawT0, preg);
                    s0 = s1;
                    s1 = s2;
                    s2 = x0;
                }
            }
        }
    }
}
#elif __NPU_ARCH__ == 2201

__aicore__ inline void ComputeConv1dSilu(
    LocalTensor<bfloat16_t> seq,
    LocalTensor<bfloat16_t> weight,
    LocalTensor<bfloat16_t> output,
    LocalTensor<float> scratch,
    int32_t width,
    int32_t len)
{
    LocalTensor<float> seqFp32 = scratch[CONV_WIDTH * width];
    LocalTensor<float> acc = seqFp32[(HIST_LEN + len) * width];
    LocalTensor<float> temp = acc[width];
    Cast(scratch, weight, RoundMode::CAST_NONE, CONV_WIDTH * width);
    Cast(seqFp32, seq, RoundMode::CAST_NONE, (HIST_LEN + len) * width);
    PipeBarrier<PIPE_V>();
    for (int32_t t = 0; t < len; ++t) {
        Mul(acc, seqFp32[t * width], scratch, width);
        PipeBarrier<PIPE_V>();
        for (int32_t tap = 1; tap < CONV_WIDTH; ++tap) {
            MulAddDst(acc, seqFp32[(t + tap) * width], scratch[tap * width], width);
            PipeBarrier<PIPE_V>();
        }
        Muls(temp, acc, -1.0f, width);
        PipeBarrier<PIPE_V>();
        Exp(temp, temp, width);
        PipeBarrier<PIPE_V>();
        Adds(temp, temp, 1.0f, width);
        PipeBarrier<PIPE_V>();
        Div(acc, acc, temp, width);
        PipeBarrier<PIPE_V>();
        Cast(output[t * width], acc, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
    }
}
#endif

template <HardEvent kEvent>
__aicore__ inline void SetFlagBuf(int32_t buf)
{
    if (buf == 0) {
        SetFlag<kEvent>(EVENT_ID0);
    } else {
        SetFlag<kEvent>(EVENT_ID1);
    }
}

template <HardEvent kEvent>
__aicore__ inline void WaitFlagBuf(int32_t buf)
{
    if (buf == 0) {
        WaitFlag<kEvent>(EVENT_ID0);
    } else {
        WaitFlag<kEvent>(EVENT_ID1);
    }
}

// Read Q/K/V and beta shards directly in the order needed by convolution and verify.
template <int32_t kHintLen, int32_t tpSize>
__aicore__ __attribute__((always_inline)) inline void run_packed_qkv_beta_conv1d(
    GM_ADDR received,
    GM_ADDR convState,
    GM_ADDR weight,
    GM_ADDR queryStartLoc,
    GM_ADDR convStateIndices,
    GM_ADDR numAcceptedTokens,
    GM_ADDR y,
    GM_ADDR betaOut,
    int32_t batch,
    int32_t capacity,
    int32_t stateSlots,
    int32_t numStateBlocks,
    int64_t cacheIndexStride,
    int64_t stateStride0,
    int64_t stateStride1,
    uint32_t flags)
{
    constexpr int32_t rankHeads = kHeads / tpSize;
    constexpr int32_t rankWidth = rankHeads * kHeadDim;
    constexpr int32_t packedStride = 3 * rankWidth + rankHeads;
    static_assert(rankWidth % kTileWidth == 0);
    constexpr int32_t dim = kChannels;
    constexpr int32_t subTileDim = kTileWidth;
    constexpr int32_t subTilesPerSeq = dim / subTileDim;

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const int32_t totalSubTiles = batch * subTilesPerSeq;
    const int32_t basePerCore = totalSubTiles / static_cast<int32_t>(coreNum);
    const int32_t remCores = totalSubTiles - basePerCore * static_cast<int32_t>(coreNum);
    const int32_t gStart = static_cast<int32_t>(coreIdx) * basePerCore +
                           ((static_cast<int32_t>(coreIdx) < remCores) ? static_cast<int32_t>(coreIdx) : remCores);
    const int32_t gCount = basePerCore + ((static_cast<int32_t>(coreIdx) < remCores) ? 1 : 0);
    if (gCount <= 0) {
        return;
    }
    const int32_t gEnd = gStart + gCount;

    GlobalTensor<bfloat16_t> recvGm, csGm, wGm, yGm, betaGm;
    recvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(received));
    csGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(convState));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(betaOut));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, UB_BYTES_CONV);
    LocalTensor<bfloat16_t> ubAll = ubBuf.Get<bfloat16_t>();
#if __NPU_ARCH__ == 3510
    __ubuf__ bfloat16_t* const ubPhysBase = (__ubuf__ bfloat16_t*)ubAll.GetPhyAddr();
#endif

    const int32_t ubStride = ((subTileDim + 127) & ~127);
    const uint16_t blkLen = static_cast<uint16_t>(subTileDim >> 4);
    const uint16_t ubGapBlk = static_cast<uint16_t>((ubStride - subTileDim) >> 4);
    const uint16_t dimGapBlk = static_cast<uint16_t>((dim - subTileDim) >> 4);
    const uint16_t csGapBlk = static_cast<uint16_t>((stateStride1 - subTileDim) >> 4);
    const DataCopyParams wParams{static_cast<uint16_t>(CONV_WIDTH), blkLen, dimGapBlk, ubGapBlk};

    const int32_t totalHeads = tpSize * rankHeads; // 96
    const int32_t betaStartCol = 3 * rankWidth;
    const int32_t qkvPlaneWidth = tpSize * rankWidth; // 12288
    constexpr int32_t kBetaUbRow = 16;          // 32 bytes >= rankHeads(12)*2B=24B

    // Defensive D-cache invalidation so dynamic ACLGraph replays see fresh qsl/cidx/nacc
    GlobalTensor<int32_t> qslDcciGm;
    qslDcciGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(queryStartLoc));
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(qslDcciGm);

    int32_t cur = gStart;
    while (cur < gEnd) {
        if (cur > gStart) {
            PipeBarrier<PIPE_ALL>();
        }
        const int32_t seq = cur / subTilesPerSeq;
        const int32_t subInSeq = cur - seq * subTilesPerSeq;
        const int32_t seqEnd = (seq + 1) * subTilesPerSeq;
        const int32_t chunkEnd = (gEnd < seqEnd) ? gEnd : seqEnd;
        const int32_t numSubTiles = chunkEnd - cur;
        const int32_t chTileStart = subInSeq * subTileDim;

        // Prefetch weight[0..3] for subTile 0 while reading metadata from GM
        DataCopy(ubAll[0], wGm[chTileStart], wParams);

        const auto qsl = (flags & kQslI64) != 0
            ? reinterpret_cast<const __gm__ int64_t*>(queryStartLoc)[seq]
            : reinterpret_cast<const __gm__ int32_t*>(queryStartLoc)[seq];
        const auto qslEnd = (flags & kQslI64) != 0
            ? reinterpret_cast<const __gm__ int64_t*>(queryStartLoc)[seq + 1]
            : reinterpret_cast<const __gm__ int32_t*>(queryStartLoc)[seq + 1];
        if (qsl < 0 || qslEnd > capacity || qslEnd <= qsl || qslEnd - qsl > kHintLen) {
            PipeBarrier<PIPE_MTE2>();
            cur = chunkEnd;
            continue;
        }
        const int32_t start = static_cast<int32_t>(qsl);
        const int32_t len = static_cast<int32_t>(qslEnd - qsl);

        // Stage beta in the upper UB region while convolution uses the lower region.
        const int32_t rankUbElems = len * kBetaUbRow;
        const bool doBeta = subInSeq == 0;
        if (doBeta) {
            const DataCopyExtParams betaRdParams{
                static_cast<uint16_t>(len),
                static_cast<uint32_t>(rankHeads * 2),
                static_cast<uint32_t>((packedStride - rankHeads) * 2),
                0,
                0};
            const DataCopyPadExtParams<bfloat16_t> betaPadCfg{false, 0, 0, static_cast<bfloat16_t>(0)};
            for (int32_t r = 0; r < tpSize; ++r) {
                const int64_t rOff = (static_cast<int64_t>(r) * capacity + start) * packedStride + betaStartCol;
                DataCopyPad(ubAll[kBetaUbBase + r * rankUbElems], recvGm[rOff], betaRdParams, betaPadCfg);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }

        const int64_t cacheOffset = seq * cacheIndexStride;
        const int64_t cacheIdx = (flags & kIndexI64) != 0
            ? reinterpret_cast<const __gm__ int64_t*>(convStateIndices)[cacheOffset]
            : reinterpret_cast<const __gm__ int32_t*>(convStateIndices)[cacheOffset];
        // RecoverSSM skips the null block and padded requests.
        if (cacheIdx > 0 && cacheIdx < numStateBlocks) {
            const int64_t acceptedTokens = (flags & kAcceptedI64) != 0
                ? reinterpret_cast<const __gm__ int64_t*>(numAcceptedTokens)[seq]
                : reinterpret_cast<const __gm__ int32_t*>(numAcceptedTokens)[seq];
            const int32_t maxOffset = stateSlots - HIST_LEN;
            const int32_t stateTokenOffset = acceptedTokens <= 1 ? 0 :
                (acceptedTokens > maxOffset + 1 ? maxOffset : static_cast<int32_t>(acceptedTokens - 1));

            const int64_t csBlockBase = static_cast<int64_t>(cacheIdx) * stateStride0;
            const int64_t csReadBase = csBlockBase + static_cast<int64_t>(stateTokenOffset) * stateStride1;
            const int64_t yWriteBase = static_cast<int64_t>(start) * dim;

            const int32_t rowsPerSlot = CONV_WIDTH + (HIST_LEN + len) + len;
            const int32_t slotElems = rowsPerSlot * ubStride;
            const int32_t seqOff = CONV_WIDTH * ubStride;
            const int32_t seqXOff = seqOff + HIST_LEN * ubStride;
            const int32_t stWrRows = HIST_LEN - 1 + len;
            const int32_t stSrcOff = seqOff + ubStride;
            const int32_t outOff = seqOff + (HIST_LEN + len) * ubStride;

            const DataCopyParams csRdParams{static_cast<uint16_t>(HIST_LEN), blkLen, csGapBlk, ubGapBlk};
            const DataCopyParams csWrParams{static_cast<uint16_t>(stWrRows), blkLen, ubGapBlk, csGapBlk};
            const DataCopyParams yWrParams{static_cast<uint16_t>(len), blkLen, ubGapBlk, dimGapBlk};

            const DataCopyExtParams xPadParams{
                static_cast<uint16_t>(len),
                static_cast<uint32_t>(subTileDim * 2),
                static_cast<uint32_t>((packedStride - subTileDim) * 2),
                static_cast<uint32_t>(ubGapBlk),
                0};
            const DataCopyPadExtParams<bfloat16_t> padCfg{false, 0, 0, static_cast<bfloat16_t>(0)};

            const int32_t p0 = chTileStart / qkvPlaneWidth;
            const int32_t rem0 = chTileStart - p0 * qkvPlaneWidth;
            const int32_t rank0 = rem0 / rankWidth;
            const int32_t inner0 = rem0 - rank0 * rankWidth;
            const int64_t recvOff0 =
                (static_cast<int64_t>(rank0) * capacity + start) * packedStride +
                static_cast<int64_t>(p0) * rankWidth + inner0;

            DataCopy(ubAll[seqOff], csGm[csReadBase + chTileStart], csRdParams);
            DataCopyPad(ubAll[seqXOff], recvGm[recvOff0], xPadParams, padCfg);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            int32_t chStart = chTileStart;

            for (int32_t subIdx = 0; subIdx < numSubTiles; ++subIdx, chStart += subTileDim) {
                const int32_t buf = subIdx & 1;
                const int32_t nextBuf = buf ^ 1;
                const int32_t base = (buf == 0) ? 0 : slotElems;

                if (subIdx + 1 < numSubTiles) {
                    if (subIdx + 1 >= 2) {
                        WaitFlagBuf<HardEvent::V_MTE2>(nextBuf);
                        WaitFlagBuf<HardEvent::MTE3_MTE2>(nextBuf);
                    }
                    const int32_t nextBase = (nextBuf == 0) ? 0 : slotElems;
                    const int32_t chNext = chStart + subTileDim;
                    const int32_t pN = chNext / qkvPlaneWidth;
                    const int32_t remN = chNext - pN * qkvPlaneWidth;
                    const int32_t rankN = remN / rankWidth;
                    const int32_t innerN = remN - rankN * rankWidth;
                    const int64_t recvOffN =
                        (static_cast<int64_t>(rankN) * capacity + start) * packedStride +
                        static_cast<int64_t>(pN) * rankWidth + innerN;

                    DataCopy(ubAll[nextBase], wGm[chNext], wParams);
                    DataCopy(ubAll[nextBase + seqOff], csGm[csReadBase + chNext], csRdParams);
                    DataCopyPad(ubAll[nextBase + seqXOff], recvGm[recvOffN], xPadParams, padCfg);
                    SetFlagBuf<HardEvent::MTE2_V>(nextBuf);
                    SetFlagBuf<HardEvent::MTE2_MTE3>(nextBuf);
                }

                // MTE3: write updated conv_state directly from UB
                WaitFlagBuf<HardEvent::MTE2_MTE3>(buf);
                DataCopy(csGm[csBlockBase + chStart], ubAll[base + stSrcOff], csWrParams);
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::MTE3_MTE2>(buf);
                }

                // VEC: four-tap convolution + SiLU.
                WaitFlagBuf<HardEvent::MTE2_V>(buf);
                if (subIdx >= 2) {
                    WaitFlagBuf<HardEvent::MTE3_V>(buf);
                }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
                __ubuf__ bfloat16_t* ubPtr = ubPhysBase + base;
                if (len == kHintLen) {
                    ComputeConv1dSiluRegbase<kHintLen, true>(
                        ubPtr + seqOff, ubPtr, ubPtr + outOff, subTileDim, ubStride, kHintLen);
                } else {
                    ComputeConv1dSiluRegbase<0, true>(
                        ubPtr + seqOff, ubPtr, ubPtr + outOff, subTileDim, ubStride, len);
                }
#elif __NPU_ARCH__ == 2201
                ComputeConv1dSilu(ubAll[base + seqOff], ubAll[base], ubAll[base + outOff],
                                  ubAll[kFloatScratch].ReinterpretCast<float>(), ubStride, len);
#endif
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::V_MTE2>(buf);
                }
                SetFlagBuf<HardEvent::V_MTE3>(buf);

                // MTE3: write y
                WaitFlagBuf<HardEvent::V_MTE3>(buf);
                DataCopy(yGm[yWriteBase + chStart], ubAll[base + outOff], yWrParams);
                if (subIdx + 2 < numSubTiles) {
                    SetFlagBuf<HardEvent::MTE3_V>(buf);
                }
            }
        } else {
            PipeBarrier<PIPE_MTE2>();
        }

        // Write one restored beta row per token, in rank order.
        if (doBeta) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            const int32_t dstOff = kBetaUbBase + tpSize * rankUbElems + 128;
            __ubuf__ uint32_t* srcU32 = (__ubuf__ uint32_t*)ubAll[kBetaUbBase].GetPhyAddr();
            __ubuf__ uint32_t* dstU32 = (__ubuf__ uint32_t*)ubAll[dstOff].GetPhyAddr();
            const int32_t rankHeadsU32 = rankHeads >> 1;
            const int32_t totalHeadsU32 = totalHeads >> 1; // 48 u32 = 96 bf16
            const int32_t ubRowU32 = kBetaUbRow >> 1;      // 8 u32
            const int32_t rankStrideU32 = len * ubRowU32;
            for (int32_t t = 0; t < len; ++t) {
                __ubuf__ uint32_t* dRow = dstU32 + t * totalHeadsU32;
                for (int32_t r = 0; r < tpSize; ++r) {
                    __ubuf__ uint32_t* sRow = srcU32 + r * rankStrideU32 + t * ubRowU32;
                    __ubuf__ uint32_t* dSeg = dRow + r * rankHeadsU32;
                    for (int32_t word = 0; word < rankHeadsU32; ++word) {
                        dSeg[word] = sRow[word];
                    }
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            DataCopy(betaGm[static_cast<int64_t>(start) * totalHeads], ubAll[dstOff], len * totalHeads);
        }

        cur = chunkEnd;
    }
}

} // namespace

// Use C linkage for the device entry point.
extern "C" __global__ __aicore__ void causal_conv1d_update_packed_qkv_beta(
    GM_ADDR received, GM_ADDR convState, GM_ADDR weight, GM_ADDR queryStartLoc,
    GM_ADDR convStateIndices, GM_ADDR numAcceptedTokens, GM_ADDR y, GM_ADDR betaOut,
    GM_ADDR convStateOut, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PackedConv1dTilingData);
    GET_TILING_DATA_WITH_STRUCT(PackedConv1dTilingData, data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#define RUN_PACKED_CONV(width, tp)                                                                                    \
    run_packed_qkv_beta_conv1d<width, tp>(received, convState, weight, queryStartLoc, convStateIndices,                  \
        numAcceptedTokens, y, betaOut, data.batch, data.capacity, data.stateSlots, data.numStateBlocks,                 \
        data.cacheIndexStride, data.stateStride0, data.stateStride1, data.flags)

    if (TILING_KEY_IS(TILING_KEY_TP8_Q4)) {
        RUN_PACKED_CONV(4, 8);
    } else if (TILING_KEY_IS(TILING_KEY_TP8_Q8)) {
        RUN_PACKED_CONV(8, 8);
#if __NPU_ARCH__ == 2201
    } else if (TILING_KEY_IS(TILING_KEY_TP16_Q4)) {
        RUN_PACKED_CONV(4, 16);
    } else if (TILING_KEY_IS(TILING_KEY_TP16_Q8)) {
        RUN_PACKED_CONV(8, 16);
#endif
    }
#undef RUN_PACKED_CONV
}
