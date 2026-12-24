// SPDX-License-Identifier: Apache-2.0
#include "packed_conv1d_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

#if __NPU_ARCH__ == 2201

using namespace AscendC;

namespace {

using namespace kda_packed_conv;

constexpr int32_t CONV_WIDTH = 4;
constexpr int32_t HIST_LEN = 3;

#include "arch22/packed_conv1d.h"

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

        // Prefetch weight[0..3] for the first channel tile while reading metadata from GM.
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
                ComputeConv1dSilu(ubAll[base + seqOff], ubAll[base], ubAll[base + outOff],
                                  ubAll[kFloatScratch].ReinterpretCast<float>(), ubStride, len);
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
    } else if (TILING_KEY_IS(TILING_KEY_TP16_Q4)) {
        RUN_PACKED_CONV(4, 16);
    } else if (TILING_KEY_IS(TILING_KEY_TP16_Q8)) {
        RUN_PACKED_CONV(8, 16);
    }
#undef RUN_PACKED_CONV
}

#endif
