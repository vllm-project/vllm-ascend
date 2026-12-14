// SPDX-License-Identifier: Apache-2.0
// Kimi BF16 O projection and ReduceScatter for Ascend 950 groups.
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include <lib/matmul_intf.h>
#include "kimi_mm_reducescatter_tiling_data.h"
#if defined(__CCE_AICORE__) && (__NPU_ARCH__ == 3510)
#include "c_api/sync/sync.h"
#include "tensor_api/tensor.h"
#endif

using namespace AscendC;

#ifdef __CCE_AICORE__

__aicore__ inline uint64_t ReadyFlagOffset(uint64_t readyFlagOff, uint32_t slot, uint32_t fromRank)
{
    return readyFlagOff + (static_cast<uint64_t>(slot * kKimiMaxRankCount + fromRank) * 64ULL);
}

__aicore__ inline uint64_t DoneFlagOffset(uint64_t doneFlagOff, uint32_t slot, uint32_t fromRank)
{
    return doneFlagOff + (static_cast<uint64_t>(slot * kKimiMaxRankCount + fromRank) * 64ULL);
}

__aicore__ inline void WritePeerFlag(uint64_t baseAddr, uint64_t byteOff, uint32_t val)
{
    volatile __gm__ uint32_t* p = reinterpret_cast<volatile __gm__ uint32_t*>(baseAddr + byteOff);
    __asm__ __volatile__("");
    *p = val;
    __asm__ __volatile__("");
    dcci((__gm__ void*)p, cache_line_t::SINGLE_CACHE_LINE);
    __asm__ __volatile__("");
    dsb(DSB_DDR);
}

__aicore__ inline void WaitPeerFlag(uint64_t baseAddr, uint64_t byteOff, uint32_t expected)
{
    volatile __gm__ uint32_t* p = reinterpret_cast<volatile __gm__ uint32_t*>(baseAddr + byteOff);
    while (true) {
        __asm__ __volatile__("");
        dcci((__gm__ void*)p, cache_line_t::SINGLE_CACHE_LINE);
        __asm__ __volatile__("");
        if (*p == expected) {
            break;
        }
    }
}

__aicore__ inline uint32_t ReadSlotSequence(volatile __gm__ uint32_t* p)
{
    __asm__ __volatile__("");
    dcci((__gm__ void*)p, cache_line_t::SINGLE_CACHE_LINE);
    __asm__ __volatile__("");
    return *p;
}

__aicore__ inline void WriteSlotSequence(volatile __gm__ uint32_t* p, uint32_t val)
{
    __asm__ __volatile__("");
    *p = val;
    __asm__ __volatile__("");
    dcci((__gm__ void*)p, cache_line_t::SINGLE_CACHE_LINE);
    __asm__ __volatile__("");
    dsb(DSB_DDR);
}

#if __NPU_ARCH__ == 3510
constexpr AscendC::MicroAPI::CastTrait kToFloat = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr AscendC::MicroAPI::CastTrait kToBf16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
template <uint32_t PeerTileElems, uint32_t RankCount>
__aicore__ inline void ReducePeerTiles(
    LocalTensor<bfloat16_t> out, LocalTensor<bfloat16_t> in, uint32_t count)
{
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    auto src = reinterpret_cast<__local_mem__ bfloat16_t*>(in.GetPhyAddr());
    auto dst = reinterpret_cast<__local_mem__ bfloat16_t*>(out.GetPhyAddr());
    uint32_t remaining = count;
    const uint16_t repeats = static_cast<uint16_t>((count + kLanes - 1) / kLanes);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> packed, output;
        RegTensor<float> sum, value;
        for (uint16_t step = 0; step < repeats; ++step) {
            const uint32_t offset = step * kLanes;
            MaskReg mask = UpdateMask<float>(remaining);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, src + offset);
            Cast<float, bfloat16_t, kToFloat>(sum, packed, mask);
#pragma unroll
            for (uint16_t peer = 1; peer < static_cast<uint16_t>(RankCount); ++peer) {
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, src + offset + peer * PeerTileElems);
                Cast<float, bfloat16_t, kToFloat>(value, packed, mask);
                Add(sum, sum, value, mask);
            }
            Cast<bfloat16_t, float, kToBf16>(output, sum, mask);
            DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + offset, output, mask);
        }
    }
}
#endif

#endif  // __CCE_AICORE__

constexpr uint16_t kKimiCubeBarrier = 4;
constexpr uint16_t kKimiCubeOutputReady = 5;
constexpr uint16_t kKimiLeftCubeOutputReady = 6;
constexpr uint16_t kKimiRightCubeBarrier = 7;
constexpr uint16_t kKimiTileConsumed = 8;
constexpr uint32_t kKimiReduceTileElems = 4096;
constexpr uint32_t kKimiFullOutputElemsPerVector =
    kKimiTileRowsPerRank * kKimiHiddenSize / kKimiVectorCores;
static_assert(kKimiFullOutputElemsPerVector % 16 == 0);
constexpr uint32_t kKimiPackedColumns = 448;
constexpr uint32_t kKimiPackedColumnGroups = kKimiHiddenSize / kKimiPackedColumns;
constexpr uint32_t kKimiPackedTileElems = 8 * kKimiPackedColumns;
constexpr uint32_t kKimiPackedReduceTiles =
    (kKimiFullOutputElemsPerVector + kKimiPackedTileElems - 1) / kKimiPackedTileElems;
constexpr uint32_t kKimiPrefillPackedTileElems = 4 * kKimiPackedColumns;
constexpr uint32_t kKimiPipelineReduceTiles =
    (kKimiPipelinePanelRowsPerRank * kKimiPipelinePanelWidth / kKimiVectorCores + kKimiPrefillPackedTileElems - 1) /
    kKimiPrefillPackedTileElems;
static_assert((kKimiMaxRankCount + kKimiPipelineReduceTiles + 4) * kKimiPrefillPackedTileElems *
              sizeof(bfloat16_t) <= 248 * 1024);
static_assert(kKimiHiddenSize % kKimiPackedColumns == 0);
static_assert(kKimiVectorCores % kKimiPackedColumnGroups == 0);
static_assert(kKimiPackedColumns * sizeof(uint16_t) % 32 == 0);

#if defined(__CCE_AICORE__) && (__NPU_ARCH__ == 3510)
__aicore__ inline void KimiReduceSmallPacked(
    GM_ADDR metadata, GM_ADDR output, uint32_t mShard, uint32_t outputRows, uint32_t rank,
    uint64_t readyOff, uint64_t doneOff)
{
    constexpr uint32_t peers = kKimiMaxRankCount;
    constexpr uint32_t columnWidth = 224;
    constexpr uint32_t columnGroups = kKimiHiddenSize / columnWidth;
    constexpr uint32_t rowGroups = kKimiVectorCores / columnGroups;
    constexpr uint32_t tileElems = (256 / peers / rowGroups) * columnWidth;
    constexpr uint16_t blockElems = 32 / sizeof(bfloat16_t);
    constexpr uint16_t rowBlocks = columnWidth / blockElems;
    constexpr uint16_t rowStride = (kKimiHiddenSize - columnWidth) / blockElems;
    static_assert(rowGroups == 2 && columnGroups * rowGroups == kKimiVectorCores);

    const uint32_t worker = GetBlockIdx();
    auto* state = reinterpret_cast<__gm__ KimiMMReduceScatterComm*>(metadata);
    const uint64_t local = state->peerPtrs[rank];
    const uint32_t seq = ReadSlotSequence(&state->slotSeq[0]) + 1;
    const uint32_t group = worker % columnGroups;
    const uint32_t lane = worker / columnGroups;
    const uint32_t first = lane * outputRows / rowGroups;
    const uint32_t last = (lane + 1) * outputRows / rowGroups;
    const uint32_t count = (last - first) * columnWidth;
    const uint32_t inputOff = ((group * peers + rank) * mShard + first) * columnWidth;

    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch, result;
    pipe.InitBuffer(scratch, peers * tileElems * sizeof(bfloat16_t));
    pipe.InitBuffer(result, tileElems * sizeof(bfloat16_t));
    auto in = scratch.Get<bfloat16_t>();
    auto out = result.Get<bfloat16_t>();

    CrossCoreWaitFlag<2, PIPE_S>(kKimiLeftCubeOutputReady);
    if (worker < peers && worker != rank) {
        WaitPeerFlag(local, ReadyFlagOffset(readyOff, 0, worker), seq);
    }
    SyncAll<true>();
    if (count != 0) {
        for (uint32_t index = 0; index < peers; ++index) {
            const uint32_t p = (index + worker) % peers;
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state->peerPtrs[(rank + p) % peers]) +
                                       inputOff, count);
            DataCopy(in[p * tileElems], source, count);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    // Every potentially remote load has retired before acknowledging.
    SyncAll<true>();
    if (worker < peers && worker != rank) {
        WritePeerFlag(state->peerPtrs[worker], DoneFlagOffset(doneOff, 0, rank), seq);
    }
    if (count != 0) {
        ReducePeerTiles<tileElems, peers>(out, in, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<bfloat16_t> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), outputRows * kKimiHiddenSize);
        const DataCopyParams copy{static_cast<uint16_t>(last - first), rowBlocks, 0, rowStride};
        DataCopy(destination[first * kKimiHiddenSize + group * columnWidth], out, copy);
    }
    PipeBarrier<PIPE_ALL>();
    if (worker < peers && worker != rank) {
        WaitPeerFlag(local, DoneFlagOffset(doneOff, 0, worker), seq);
    }
    if (worker == 0) {
        WriteSlotSequence(&state->slotSeq[0], seq);
    }
}
#endif

template <bool RegisterReduce, uint16_t ProducerFlag, uint32_t RegisterOutputTiles = 2,
          bool PackedColumns = false, uint32_t PackedWidth = kKimiHiddenSize,
          uint32_t PackedTileElems = kKimiPackedTileElems, uint32_t RankCount = kKimiMaxRankCount>
__aicore__ inline void KimiReduceScatterPanel(
    GM_ADDR metaAddr,
    GM_ADDR outAddr,
    uint32_t mShard,
    uint32_t outputRows,
    uint32_t nChunk,
    uint32_t outColOff,
    uint32_t rank,
    uint32_t slot,
    uint64_t slotDataBytes,
    uint64_t readyFlagOff,
    uint64_t doneFlagOff)
{
#if defined(__CCE_AICORE__) && (__NPU_ARCH__ == 3510)
    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum() * GetTaskRatio();

    __gm__ KimiMMReduceScatterComm* meta = reinterpret_cast<__gm__ KimiMMReduceScatterComm*>(metaAddr);
    uint64_t peerPtrs[RankCount];
    for (uint32_t r = 0; r < RankCount; ++r) {
        peerPtrs[r] = meta->peerPtrs[r];
    }
    const uint64_t localBase = peerPtrs[rank];

    const uint32_t slotSeq = ReadSlotSequence(&meta->slotSeq[slot]) + 1;
    const uint64_t slotByteOff = static_cast<uint64_t>(slot) * slotDataBytes;

    constexpr uint32_t TileElems = PackedColumns ? PackedTileElems : kKimiReduceTileElems;
    constexpr uint32_t outputTiles = RegisterReduce ? RegisterOutputTiles : 1;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufInAll, bufAcc, bufTmp, bufOut;
    pipe.InitBuffer(bufInAll, RankCount * TileElems * sizeof(bfloat16_t));
    pipe.InitBuffer(bufAcc, TileElems * sizeof(float));
    pipe.InitBuffer(bufTmp, TileElems * sizeof(float));
    pipe.InitBuffer(bufOut, outputTiles * TileElems * sizeof(bfloat16_t));

    const uint64_t shardElems = static_cast<uint64_t>(mShard) * nChunk;
    const uint64_t outputElems = static_cast<uint64_t>(outputRows) * nChunk;

    // Cube has already written the panel to this rank's symmetric slot.
    CrossCoreWaitFlag<2, PIPE_S>(ProducerFlag);
    if (bid < RankCount && bid != rank) {
        WritePeerFlag(peerPtrs[bid], ReadyFlagOffset(readyFlagOff, slot, rank), slotSeq);
        WaitPeerFlag(localBase, ReadyFlagOffset(readyFlagOff, slot, bid), slotSeq);
    }
    SyncAll<true>();

    // Read all rank contributions, accumulate in FP32 and round once to BF16.
    {
        const uint64_t chunks16 = outputElems / 16ULL;
        const uint64_t baseC = chunks16 / bnum;
        const uint64_t remC = chunks16 % bnum;
        const uint64_t myC = baseC + (bid < remC ? 1ULL : 0ULL);
        const uint64_t myStartC = bid * baseC + (bid < remC ? bid : remC);
        constexpr uint32_t packedColumnGroups = PackedWidth / kKimiPackedColumns;
        const uint32_t columnGroup = bid % packedColumnGroups;
        const uint32_t rowGroup = bid / packedColumnGroups;
        constexpr uint32_t packedRowGroups = kKimiVectorCores / packedColumnGroups;
        const uint32_t firstOutputRow = rowGroup * outputRows / packedRowGroups;
        const uint32_t lastOutputRow = (rowGroup + 1) * outputRows / packedRowGroups;
        const uint64_t myElemOff = PackedColumns ? firstOutputRow * kKimiPackedColumns : myStartC * 16ULL;
        const uint64_t myElems = PackedColumns ? (lastOutputRow - firstOutputRow) * kKimiPackedColumns : myC * 16ULL;

        if (myElems > 0ULL) {
            LocalTensor<bfloat16_t> inPeers = bufInAll.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> outUb = bufOut.Get<bfloat16_t>();

            const uint64_t rankShardElemOff = PackedColumns
                ? (static_cast<uint64_t>(columnGroup) * RankCount + rank) * mShard * kKimiPackedColumns
                : static_cast<uint64_t>(rank) * shardElems;
            const bool isContigOut = nChunk == kKimiHiddenSize;
            GlobalTensor<bfloat16_t> outGmContig;
            if (isContigOut || PackedColumns) {
                outGmContig.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr),
                                            static_cast<uint64_t>(outputRows) * kKimiHiddenSize);
            }

            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if constexpr (!RegisterReduce) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }

            for (uint64_t tOff = 0ULL; tOff < myElems; tOff += TileElems) {
                const uint32_t curElems = static_cast<uint32_t>(
                    (myElems - tOff > TileElems) ? TileElems : (myElems - tOff));

                // Queue the peer reads together before waiting on MTE2.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                for (uint32_t k = 0; k < RankCount; ++k) {
                    const uint32_t rPeer = (rank + k) % RankCount;
                    GlobalTensor<bfloat16_t> srcPeer;
                    srcPeer.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(peerPtrs[rPeer] + slotByteOff) +
                            rankShardElemOff + myElemOff + tOff,
                        curElems);
                    DataCopy(inPeers[static_cast<uint64_t>(k) * TileElems], srcPeer, curElems);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                // The register path retains the rank order and rounds once.
                LocalTensor<bfloat16_t> tileOut = outUb;
                if constexpr (RegisterReduce) {
                    tileOut = outUb[tOff];
                    ReducePeerTiles<TileElems, RankCount>(tileOut, inPeers, curElems);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                } else {
                    auto accUb = bufAcc.Get<float>();
                    auto tmpUb = bufTmp.Get<float>();
                    Cast(accUb, inPeers[0], RoundMode::CAST_NONE, curElems);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 1U; k < RankCount; ++k) {
                        Cast(tmpUb, inPeers[static_cast<uint64_t>(k) * TileElems], RoundMode::CAST_NONE, curElems);
                        PipeBarrier<PIPE_V>();
                        Add(accUb, accUb, tmpUb, curElems);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    Cast(tileOut, accUb, RoundMode::CAST_RINT, curElems);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                if constexpr (PackedColumns) {
                    // Each packed input tile is contiguous; store its rows directly into the final ND tensor.
                    const uint32_t row = (myElemOff + tOff) / kKimiPackedColumns;
                    const uint32_t col = outColOff + columnGroup * kKimiPackedColumns;
                    constexpr uint32_t elemsPerBlock = 32 / sizeof(bfloat16_t);
                    constexpr uint16_t rowBlocks = kKimiPackedColumns / elemsPerBlock;
                    constexpr uint16_t dstStride = (kKimiHiddenSize - kKimiPackedColumns) / elemsPerBlock;
                    const DataCopyParams copy{
                        static_cast<uint16_t>(curElems / kKimiPackedColumns), rowBlocks, 0, dstStride};
                    DataCopy(outGmContig[row * kKimiHiddenSize + col], tileOut, copy);
                } else if (isContigOut) {
                    DataCopy(outGmContig[myElemOff + tOff], tileOut, curElems);
                } else {
                    // 32B-aligned strided direct write into out[row, outColOff + col] (zero post-concat).
                    uint64_t rem = curElems;
                    uint64_t ubOff = 0ULL;
                    uint64_t linOff = myElemOff + tOff;
                    while (rem > 0ULL) {
                        const uint64_t row = linOff / nChunk;
                        const uint64_t col = linOff % nChunk;
                        const uint64_t rowRoom = static_cast<uint64_t>(nChunk) - col;
                        const uint32_t seg = static_cast<uint32_t>((rem < rowRoom) ? rem : rowRoom);
                        GlobalTensor<bfloat16_t> dstRow;
                        dstRow.SetGlobalBuffer(
                            reinterpret_cast<__gm__ bfloat16_t*>(outAddr) +
                                row * kKimiHiddenSize + outColOff + col,
                            seg);
                        DataCopy(dstRow, tileOut[ubOff], seg);
                        linOff += seg;
                        ubOff += seg;
                        rem -= seg;
                    }
                }
                if constexpr (!RegisterReduce) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
            }

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if constexpr (!RegisterReduce) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    }

    // Acknowledge that all local reads and stores have completed before a peer reuses the slot.
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    if (bid < RankCount && bid != rank) {
        WritePeerFlag(peerPtrs[bid], DoneFlagOffset(doneFlagOff, slot, rank), slotSeq);
        WaitPeerFlag(localBase, DoneFlagOffset(doneFlagOff, slot, bid), slotSeq);
    }
    SyncAll<true>();
    if (bid == 0U) {
        WriteSlotSequence(&meta->slotSeq[slot], slotSeq);
    }
#endif
}

#if defined(__CCE_AICORE__) && (__NPU_ARCH__ == 3510)
constexpr uint32_t kKimiHalfWidth = kKimiHiddenSize / 2;
using KimiND = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using KimiNZ = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;

template <uint32_t TileM, uint32_t TileN>
__aicore__ constexpr MatmulConfig KimiMatmulConfig()
{
    auto config = GetMDLConfig(false, false, 0, false, false, false, true, true, false);
    // A K tile of 64 leaves room to double-buffer the BF16 weight tile in L0B.
    if constexpr (TileM >= 256) {
        config.basicM = 128;
    } else if constexpr (TileM >= 192) {
        config.basicM = 96;
    } else {
        config.basicM = TileM < 64 ? TileM : 64;
    }
    config.basicN = TileN == 448 ? 256 : TileN;
    config.basicK = 64;
    config.singleCoreM = TileM;
    config.singleCoreN = TileN;
    config.singleCoreK = kKimiLocalInputSize;
    config.enableSetBias = false;
    if constexpr (TileN == kKimiPackedColumns) {
        // Stagger the initial K stage and keep ping/pong in opposite L1 halves.
        config.enableKdimReorderLoad = true;
        config.enableL1BankConflictOptimise = true;
    }
    return config;
}

template <uint32_t TileM, uint32_t TileN, bool ResidentWeight, uint32_t BaseRows>
__aicore__ constexpr auto KimiMatmulTiling()
{
    auto config = KimiMatmulConfig<TileM, TileN>();
    if constexpr (BaseRows != 0) {
        constexpr uint32_t baseN = TileN == 448 ? 256 : TileN;
        static_assert(BaseRows * baseN * sizeof(float) <= 256 * 1024);
        static_assert(2 * BaseRows * 64 * sizeof(bfloat16_t) <= 64 * 1024);
        config.basicM = BaseRows;
    }
    if constexpr (ResidentWeight) {
        config.iterateOrder = IterateOrder::ORDER_M;
    }
    auto tiling = GetMatmulApiTiling<KimiND, KimiNZ, KimiND, KimiND>(config);
    if constexpr (ResidentWeight) {
        // Each Cube owns one complete K-by-N NZ panel. Two A panels
        // stream through L1 in chunks of four MMAD K steps.
        constexpr uint32_t baseM = BaseRows == 0 ? 128 : BaseRows;
        constexpr uint32_t aK = baseM == 256 ? 128 : 256;
        constexpr uint32_t baseK = 64;
        constexpr uint32_t aBytes = 2 * baseM * aK * sizeof(bfloat16_t);
        constexpr uint32_t bBytes = TileN * kKimiLocalInputSize * sizeof(bfloat16_t);
        static_assert(aBytes + bBytes <= 512 * 1024);
        tiling.stepM = 1;
        tiling.stepN = 1;
        tiling.stepKa = aK / baseK;
        tiling.stepKb = kKimiLocalInputSize / baseK;
        tiling.depthA1 = 2 * tiling.stepKa;
        tiling.depthB1 = tiling.stepKb;
        tiling.iterateOrder = static_cast<int32_t>(IterateOrder::ORDER_M);
        tiling.shareL1Size = aBytes + bBytes;
    } else if constexpr (TileN == 448) {
        constexpr uint32_t baseN = 256;
        constexpr uint32_t baseK = 64;
        // Stage six equal K panels on both operands. The largest ping/pong half is 224 KiB.
        constexpr uint32_t aK = 256;
        constexpr uint32_t bK = 256;
        constexpr uint32_t aBuffers = 2;
        constexpr uint32_t bBuffers = 2;
        static_assert(kKimiLocalInputSize % aK == 0 && aK % baseK == 0);
        static_assert(kKimiLocalInputSize % bK == 0 && bK % baseK == 0);
        static_assert(aK % bK == 0 || bK % aK == 0);
        constexpr uint32_t aBytes = aBuffers * BaseRows * aK * sizeof(bfloat16_t);
        constexpr uint32_t bBytes = bBuffers * baseN * bK * sizeof(bfloat16_t);
        static_assert(aBytes + bBytes <= 512 * 1024);
        static_assert(aBytes / aBuffers + bBytes / bBuffers <= 256 * 1024);
        tiling.stepM = 1;
        tiling.stepN = 1;
        tiling.stepKa = aK / baseK;
        tiling.stepKb = bK / baseK;
        tiling.depthA1 = aBuffers * tiling.stepKa;
        tiling.depthB1 = bBuffers * tiling.stepKb;
        tiling.dbL0C = 1;
        tiling.shareL1Size = aBytes + bBytes;
    }
    return tiling;
}

template <uint32_t TileM, uint32_t TileN, uint32_t Width, bool BalanceRows = false,
          bool ResidentWeight = false, uint32_t BaseRows = 0, bool PackedColumns = false,
          bool RankStridedRows = false>
__aicore__ inline void KimiProject(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t m, uint64_t inputShardRows = 0)
{
    constexpr uint32_t kColumnTiles = Width / TileN;
    static_assert(Width % TileN == 0);
    static_assert(kColumnTiles * (BalanceRows ? 2U : 1U) <= kKimiCubeCores);
    // Balance GEMM workers. The RS still consumes all rows of its hidden columns.
    // Packed full-width GEMM stores each column group as contiguous rows.
    // Balanced panels use at most two row groups, each rounded up to 16 rows.
    const uint32_t rowTile = RankStridedRows ? m / kKimiMaxRankCount : (BalanceRows ? ((m + 31) / 32) * 16 : TileM);
    const uint32_t tileCount = ((m + rowTile - 1) / rowTile) * kColumnTiles;
    const uint32_t core = GetBlockIdx();
    if (core >= tileCount) {
        return;
    }

    GlobalTensor<bfloat16_t> activations, weight, output;
    const uint64_t inputRows = RankStridedRows ? (kKimiMaxRankCount - 1) * inputShardRows + rowTile : m;
    activations.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a), inputRows * kKimiLocalInputSize);
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b), Width * kKimiLocalInputSize);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c), m * Width);

    constexpr static auto kTiling = KimiMatmulTiling<TileM, TileN, ResidentWeight, BaseRows>();
    TPipe pipe;
    Matmul<KimiND, KimiNZ, KimiND, KimiND, kTiling> mm;
    mm.Init(static_cast<AscendC::tiling::TCubeTiling*>(nullptr), &pipe);

    for (uint32_t tile = core; tile < tileCount; tile += GetBlockNum()) {
        const uint32_t row = (tile / kColumnTiles) * rowTile;
        const uint32_t column = (tile % kColumnTiles) * TileN;
        const uint32_t activeRows = m - row < rowTile ? m - row : rowTile;
        mm.SetOrgShape(m, PackedColumns ? TileN : Width, kKimiLocalInputSize);
        mm.SetSingleShape(activeRows, TileN, kKimiLocalInputSize);
        const uint64_t inputRow = RankStridedRows ? (tile / kColumnTiles) * inputShardRows : row;
        mm.SetTensorA(activations[inputRow * kKimiLocalInputSize]);
        mm.SetTensorB(weight[column * kKimiLocalInputSize]);
        const uint32_t outputOffset = PackedColumns ? column * m + row * TileN : row * Width + column;
        mm.IterateAll(output[outputOffset]);
        mm.End();
    }
}

template <uint32_t Width, uint32_t TileN>
__aicore__ inline void KimiProjectCompactPanel(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t m)
{
    if (m <= 192) {
        KimiProject<96, TileN, Width, true, false, 96>(a, b, c, m);
    } else if (m <= 256) {
        KimiProject<128, TileN, Width, true, false, 128>(a, b, c, m);
    } else if (m <= 384) {
        KimiProject<192, TileN, Width, true, false, 192>(a, b, c, m);
    } else {
        KimiProject<384, TileN, Width, true, false, 192>(a, b, c, m);
    }
}

__aicore__ inline void KimiProjectPanel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t m, uint32_t width, KimiCubePolicy policy)
{
    if (width == 3072) {
        if (policy == KimiCubePolicy::SkewDeepRows) {
            KimiProject<256, 192, 3072, true, false, 256>(a, b, c, m);
        } else {
            KimiProjectCompactPanel<3072, 192>(a, b, c, m);
        }
    } else if (width == 4096) {
        if (policy == KimiCubePolicy::SkewDeepRows) {
            KimiProject<256, 256, 4096, true, false, 256>(a, b, c, m);
        } else {
            KimiProjectCompactPanel<4096, 256>(a, b, c, m);
        }
    } else {
        KimiProjectCompactPanel<kKimiHalfWidth, 224>(a, b, c, m);
    }
}

namespace kimiTensor = asc::te;  // codespell:ignore te

struct KimiPrefillL1Allocation {
    using TraitType = kimiTensor::gm_to_l1_trait;
    static constexpr TraitType value{true};
};

template <uint32_t MaxRows, uint32_t StageK, uint32_t Stages>
__aicore__ inline void KimiProjectSmallDirect(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rows)
{
    using Data = bfloat16_t;
    using ND = kimiTensor::nd_ext_layout_ptn;
    using NZ = kimiTensor::nz_layout_ptn;
    using ZN = kimiTensor::zn_layout_ptn;
    constexpr uint32_t k = kKimiLocalInputSize;
    constexpr uint32_t n = kKimiHiddenSize / kKimiCubeCores;
    constexpr uint32_t cubeK = 64;

    constexpr uint32_t l0Half = 32 * 1024;
    constexpr uint32_t aStageBytes = MaxRows * StageK * sizeof(Data);
    constexpr uint32_t l1SlotBytes = aStageBytes + StageK * n * sizeof(Data);
    static_assert(Stages * l1SlotBytes <= 512 * 1024);
    static_assert(MaxRows * cubeK * sizeof(Data) <= l0Half && cubeK * n * sizeof(Data) <= l0Half);
    static_assert(MaxRows * n * sizeof(float) <= 256 * 1024 && k % StageK == 0 && StageK % cubeK == 0);

    const uint32_t column = GetBlockIdx() * n;
    auto input = kimiTensor::make_tensor(
        kimiTensor::make_mem_ptr<kimiTensor::location::gm>(reinterpret_cast<__gm__ Data*>(a)),
        kimiTensor::make_frame_layout<ND, kimiTensor::layout_trait_default<Data>>(rows, k));
    auto weight = kimiTensor::make_tensor(
        kimiTensor::make_mem_ptr<kimiTensor::location::gm>(reinterpret_cast<__gm__ Data*>(b) + column * k),
        kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(k, n));
    auto accum = kimiTensor::make_tensor(
        kimiTensor::make_mem_ptr<kimiTensor::location::l0c, float>(0),
        kimiTensor::make_frame_layout<NZ, kimiTensor::_16>(rows, n));
    constexpr auto stage = kimiTensor::make_copy(kimiTensor::copy_gm_to_l1{}, KimiPrefillL1Allocation{});
    constexpr auto loadA = kimiTensor::make_copy(kimiTensor::copy_l1_to_l0a{});
    constexpr auto loadB = kimiTensor::make_copy(kimiTensor::copy_l1_to_l0b{});
    constexpr auto gemm = kimiTensor::make_mmad(kimiTensor::mmad_operation{}, kimiTensor::mmad_trait_default{});
    constexpr auto write = kimiTensor::make_copy(kimiTensor::copy_l0c_to_gm{});

    SetMMLayoutTransform(true);
    for (uint32_t slot = 0; slot < Stages; ++slot) {
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    for (uint32_t stageCol = 0; stageCol < k; stageCol += StageK) {
        const uint32_t stageSlot = (stageCol / StageK) % Stages;
        const auto stageEvent = static_cast<event_t>(stageSlot);
        const uint32_t l1Base = stageSlot * l1SlotBytes;
        auto aStage = kimiTensor::make_tensor(
            kimiTensor::make_mem_ptr<kimiTensor::location::l1, Data>(l1Base),
            kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(rows, StageK));
        auto bStage = kimiTensor::make_tensor(
            kimiTensor::make_mem_ptr<kimiTensor::location::l1, Data>(l1Base + aStageBytes),
            kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(StageK, n));
        WaitFlag<HardEvent::MTE1_MTE2>(stageEvent);
        kimiTensor::copy(stage, aStage, input.slice(kimiTensor::make_coord(0u, stageCol), kimiTensor::make_shape(rows, StageK)));
        kimiTensor::copy(stage, bStage, weight.slice(kimiTensor::make_coord(stageCol, 0u), kimiTensor::make_shape(StageK, n)));
        SetFlag<HardEvent::MTE2_MTE1>(stageEvent);
        WaitFlag<HardEvent::MTE2_MTE1>(stageEvent);
        for (uint32_t kk = 0; kk < StageK; kk += cubeK) {
            const uint32_t slot = ((stageCol + kk) / cubeK) % 2;
            const uint32_t l0Base = slot * l0Half;
            const auto operandEvent = static_cast<event_t>(slot);
            auto aTile = kimiTensor::make_tensor(
                kimiTensor::make_mem_ptr<kimiTensor::location::l0a, Data>(l0Base),
                kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(rows, cubeK));
            auto bTile = kimiTensor::make_tensor(
                kimiTensor::make_mem_ptr<kimiTensor::location::l0b, Data>(l0Base),
                kimiTensor::make_frame_layout<ZN, kimiTensor::layout_trait_default<Data>>(cubeK, n));
            WaitFlag<HardEvent::M_MTE1>(operandEvent);
            kimiTensor::copy(loadA, aTile, aStage.slice(kimiTensor::make_coord(0u, kk), kimiTensor::make_shape(rows, cubeK)));
            kimiTensor::copy(loadB, bTile, bStage.slice(kimiTensor::make_coord(kk, 0u), kimiTensor::make_shape(cubeK, n)));
            SetFlag<HardEvent::MTE1_M>(operandEvent);
            WaitFlag<HardEvent::MTE1_M>(operandEvent);
            const auto flag = stageCol + kk + cubeK == k ? kimiTensor::unit_flag_mode::enable_update :
                                                            kimiTensor::unit_flag_mode::enable_keep;
            const kimiTensor::mmad_params matmul{static_cast<uint16_t>(rows), n, cubeK, flag, stageCol + kk == 0};
            kimiTensor::mmad(gemm.with(matmul), accum, aTile, bTile);
            SetFlag<HardEvent::M_MTE1>(operandEvent);
        }
        SetFlag<HardEvent::MTE1_MTE2>(stageEvent);
    }
    for (uint32_t slot = 0; slot < Stages; ++slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    auto shape = kimiTensor::make_shape(kimiTensor::make_shape(kimiTensor::_1{}, rows), kimiTensor::make_shape(kimiTensor::_1{}, n));
    auto stride = kimiTensor::make_stride(kimiTensor::make_stride(kimiTensor::_0{}, n), kimiTensor::make_stride(kimiTensor::_0{}, kimiTensor::_1{}));
    auto output = kimiTensor::make_tensor(
        kimiTensor::make_mem_ptr<kimiTensor::location::gm>(reinterpret_cast<__gm__ Data*>(c) + column * rows),
        kimiTensor::make_pattern_layout<ND, kimiTensor::layout_trait_default<Data>>(shape, stride));
    const kimiTensor::l0c_to_gm_params fixpipe{kimiTensor::unit_flag_mode::enable_update};
    kimiTensor::copy(write.with(fixpipe), output, accum);
    PipeBarrier<PIPE_ALL>();
    SetMMLayoutTransform(false);
}

__aicore__ inline void KimiProjectFull(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t m)
{
    if (m <= 16) {
        KimiProject<16, 224, kKimiHiddenSize, false, false, 0, true>(a, b, c, m);
    } else if (m <= 32) {
        KimiProject<32, 224, kKimiHiddenSize, false, false, 0, true>(a, b, c, m);
    } else if (m <= 64) {
        KimiProject<64, 224, kKimiHiddenSize, false, false, 0, true>(a, b, c, m);
    } else if (m <= 128) {
        KimiProjectSmallDirect<128, 128, 4>(a, b, c, m);
    } else if (m <= 256) {
        KimiProjectSmallDirect<256, 128, 4>(a, b, c, m);
    } else {
        // Keep 32 workers and fit two basic M tiles to each Cube row group.
        if (m <= 576) {
            KimiProject<kKimiTileRows / 2, kKimiPackedColumns, kKimiHiddenSize, true, false, 144, true>(a, b, c, m);
        } else if (m <= 640) {
            KimiProject<kKimiTileRows / 2, kKimiPackedColumns, kKimiHiddenSize, true, false, 160, true>(a, b, c, m);
        } else if (m <= 704) {
            KimiProject<kKimiTileRows / 2, kKimiPackedColumns, kKimiHiddenSize, true, false, 176, true>(a, b, c, m);
        } else {
            KimiProject<kKimiTileRows / 2, kKimiPackedColumns, kKimiHiddenSize, true, false, 192, true>(a, b, c, m);
        }
    }
}

template <uint16_t Flag>
__aicore__ inline void KimiCubeFence()
{
    PipeBarrier<PIPE_ALL>();
    dsb(DSB_DDR);
    CrossCoreSetFlag<0, PIPE_FIX>(Flag);
    CrossCoreWaitFlag<0, PIPE_S>(Flag);
}

__aicore__ inline auto KimiPrefillOutputLayout(uint32_t rows, uint32_t columns)
{
    const auto shape = kimiTensor::make_shape(
        kimiTensor::make_shape(kimiTensor::_1{}, rows), kimiTensor::make_shape(kimiTensor::_1{}, columns));
    const auto stride = kimiTensor::make_stride(
        kimiTensor::make_stride(kimiTensor::_0{}, kKimiPackedColumns),
        kimiTensor::make_stride(kimiTensor::_0{}, kimiTensor::_1{}));
    return kimiTensor::make_pattern_layout<kimiTensor::nd_ext_layout_ptn, kimiTensor::layout_trait_default<bfloat16_t>>(
        shape, stride);
}

template <uint32_t RankCount, bool HasPadding>
__aicore__ inline void KimiProjectPrefillTiles(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rows, uint64_t inputShardRows, uint32_t dimK, uint64_t validInputRows)
{
    using Data = bfloat16_t;
    using ND = kimiTensor::nd_ext_layout_ptn;
    using NZ = kimiTensor::nz_layout_ptn;
    using ZN = kimiTensor::zn_layout_ptn;
    constexpr uint32_t cube = 16;
    constexpr uint32_t maxRows = 256;
    constexpr uint32_t columns = 224;
    constexpr uint32_t stageK = 256;
    constexpr uint32_t cubeK = 64;
    constexpr uint32_t columnTiles = kKimiPipelinePanelWidth / columns;
    constexpr uint32_t stripesPerCore = RankCount * columnTiles / kKimiCubeCores;
    constexpr uint32_t l1SlotBytes = 256 * 1024;
    constexpr uint32_t l0OperandSlotBytes = 32 * 1024;
    constexpr uint32_t l0ResultSlotBytes = 128 * 1024;
    constexpr uint32_t maxABytes = maxRows * stageK * sizeof(Data);
    static_assert(kKimiPipelinePanelWidth % columns == 0 && kKimiPackedColumns % columns == 0);
    static_assert(stripesPerCore * kKimiCubeCores == RankCount * columnTiles);
    static_assert(maxABytes + columns * stageK * sizeof(Data) <= l1SlotBytes);
    static_assert(maxRows * cubeK * sizeof(Data) <= l0OperandSlotBytes);
    static_assert(columns * cubeK * sizeof(Data) <= l0OperandSlotBytes);
    static_assert(maxRows * columns * sizeof(float) <= 2 * l0ResultSlotBytes);
    static_assert(kKimiLocalInputSize % stageK == 0 && stageK % cubeK == 0);
    const uint32_t core = GetBlockIdx();
    const uint32_t firstStripe = core / columnTiles * stripesPerCore;
    const uint32_t column = core % columnTiles * columns;
    const uint32_t outputColumn = column / kKimiPackedColumns * (rows * RankCount) * kKimiPackedColumns +
                                  column % kKimiPackedColumns;
    const uint32_t rowTiles = (rows + maxRows - 1) / maxRows;
    const uint32_t cubeRows = (rows + cube * rowTiles - 1) / (cube * rowTiles) * cube;
    const bool doubleResult = cubeRows * columns * sizeof(float) <= l0ResultSlotBytes;

    auto weight = kimiTensor::make_tensor(
        kimiTensor::make_mem_ptr<kimiTensor::location::gm>(reinterpret_cast<__gm__ Data*>(b) + column * dimK),
        kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(dimK, columns));
    constexpr auto stage = kimiTensor::make_copy(kimiTensor::copy_gm_to_l1{}, KimiPrefillL1Allocation{});
    constexpr auto loadA = kimiTensor::make_copy(kimiTensor::copy_l1_to_l0a{});
    constexpr auto loadB = kimiTensor::make_copy(kimiTensor::copy_l1_to_l0b{});
    constexpr auto fp32Matmul = kimiTensor::make_mmad(kimiTensor::mmad_operation{}, kimiTensor::mmad_trait_default{});
    constexpr auto writeResult = kimiTensor::make_copy(kimiTensor::copy_l0c_to_gm{});
    const kimiTensor::l0c_to_gm_params fixpipe{kimiTensor::unit_flag_mode::enable_update};

    SetMMLayoutTransform(true);
    uint32_t resultSlot = 0;
    for (uint32_t stripe = firstStripe; stripe < firstStripe + stripesPerCore; ++stripe) {
        for (uint32_t row = 0; row < rows; row += cubeRows) {
            uint32_t actualM = rows - row < cubeRows ? rows - row : cubeRows;
            const uint64_t sourceRow = stripe * inputShardRows + row;
            if constexpr (HasPadding) {
                if (sourceRow >= validInputRows) {
                    continue;
                }
                const uint64_t available = validInputRows - sourceRow;
                actualM = available < actualM ? available : actualM;
            }
            auto input = kimiTensor::make_tensor(
                kimiTensor::make_mem_ptr<kimiTensor::location::gm>(reinterpret_cast<__gm__ Data*>(a) +
                                                                  sourceRow * dimK),
                kimiTensor::make_frame_layout<ND, kimiTensor::layout_trait_default<Data>>(actualM, dimK));
            auto accum = kimiTensor::make_tensor(
                kimiTensor::make_mem_ptr<kimiTensor::location::l0c, float>(resultSlot * l0ResultSlotBytes),
                kimiTensor::make_frame_layout<NZ, kimiTensor::_16>(actualM, columns));
            for (uint32_t kStage = 0; kStage < dimK; kStage += stageK) {
                const uint32_t slot = (kStage / stageK) % 2;
                const uint32_t l1Base = slot * l1SlotBytes;
                auto aStage = kimiTensor::make_tensor(
                    kimiTensor::make_mem_ptr<kimiTensor::location::l1, Data>(l1Base),
                    kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(actualM, stageK));
                auto bStage = kimiTensor::make_tensor(
                    kimiTensor::make_mem_ptr<kimiTensor::location::l1, Data>(l1Base + maxABytes),
                    kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(stageK, columns));
                asc_lock(PIPE_MTE2, slot);
                kimiTensor::copy(
                    stage, aStage, input.slice(kimiTensor::make_coord(0u, kStage), kimiTensor::make_shape(actualM, stageK)));
                kimiTensor::copy(
                    stage, bStage, weight.slice(kimiTensor::make_coord(kStage, 0u), kimiTensor::make_shape(stageK, columns)));
                asc_unlock(PIPE_MTE2, slot);
                for (uint32_t k = 0; k < stageK; k += cubeK) {
                    const uint32_t operandSlot = (k / cubeK) % 2;
                    const uint32_t l0Base = operandSlot * l0OperandSlotBytes;
                    const uint32_t operandLock = operandSlot + 4;
                    auto aTile = kimiTensor::make_tensor(
                        kimiTensor::make_mem_ptr<kimiTensor::location::l0a, Data>(l0Base),
                        kimiTensor::make_frame_layout<NZ, kimiTensor::layout_trait_default<Data>>(actualM, cubeK));
                    auto bTile = kimiTensor::make_tensor(
                        kimiTensor::make_mem_ptr<kimiTensor::location::l0b, Data>(l0Base),
                        kimiTensor::make_frame_layout<ZN, kimiTensor::layout_trait_default<Data>>(cubeK, columns));
                    asc_lock(PIPE_MTE1, slot);
                    asc_lock(PIPE_MTE1, operandLock);
                    kimiTensor::copy(loadA, aTile, aStage.slice(kimiTensor::make_coord(0u, k), kimiTensor::make_shape(actualM, cubeK)));
                    kimiTensor::copy(loadB, bTile, bStage.slice(kimiTensor::make_coord(k, 0u), kimiTensor::make_shape(cubeK, columns)));
                    asc_unlock(PIPE_MTE1, slot);
                    asc_unlock(PIPE_MTE1, operandLock);
                    const bool finalK = kStage + k + cubeK == dimK;
                    const auto unit = finalK ? kimiTensor::unit_flag_mode::enable_update : kimiTensor::unit_flag_mode::enable_keep;
                    const kimiTensor::mmad_params matmul{static_cast<uint16_t>(actualM), columns, cubeK, unit, kStage + k == 0};
                    asc_lock(PIPE_M, operandLock);
                    kimiTensor::mmad(fp32Matmul.with(matmul), accum, aTile, bTile);
                    asc_unlock(PIPE_M, operandLock);
                }
            }
            auto output = kimiTensor::make_tensor(
                kimiTensor::make_mem_ptr<kimiTensor::location::gm>(
                    reinterpret_cast<__gm__ Data*>(c) + outputColumn + (stripe * rows + row) * kKimiPackedColumns),
                KimiPrefillOutputLayout(actualM, columns));
            kimiTensor::copy(writeResult.with(fixpipe), output, accum);
            resultSlot ^= static_cast<uint32_t>(doubleResult);
        }
    }
    PipeBarrier<PIPE_ALL>();
    SetMMLayoutTransform(false);
}

template <uint32_t RankCount, bool HasPadding = false>
__aicore__ inline void KimiProjectPipeline(
    GM_ADDR input, GM_ADDR weight, GM_ADDR symmetricData, GM_ADDR meta, GM_ADDR output,
    uint64_t shardRows, uint64_t outputRows, uint32_t rank, uint32_t inputSize,
    uint64_t slotBytes, uint64_t readyOff, uint64_t doneOff, uint64_t validInputRows = 0)
{
    // Spread the remainder among the tiles to avoid a mostly empty last tile.
    // Every rank uses the same split and the same rotating scratch slot.
    constexpr uint64_t maxPanelRows = 256;
    const uint64_t rowTiles = (shardRows + maxPanelRows - 1) / maxPanelRows;
    const uint64_t tiles = rowTiles * kKimiPipelinePanels;
    const uint32_t baseRows = shardRows / rowTiles;
    const uint64_t extraRows = shardRows % rowTiles;
    const uint32_t remainder = shardRows % maxPanelRows;
    // Preserve full Cube tiles when the last iteration carries a short tail.
    const bool tinyTail = rowTiles > 1 && remainder != 0 && remainder <= 32;
    uint64_t row = 0;
    for (uint64_t tile = 0; tile < tiles; ++tile) {
        const uint64_t rowTile = tile / kKimiPipelinePanels;
        const uint32_t rows = tinyTail
            ? (rowTile + 1 == rowTiles ? remainder : maxPanelRows)
            : baseRows + (rowTile < extraRows ? 1U : 0U);
        const uint32_t slot = tile % kKimiSlotCount;
        const uint32_t panel = tile % kKimiPipelinePanels;
        const uint32_t column = panel * kKimiPipelinePanelWidth;
        if ASCEND_IS_AIC {
            // AIV retires tiles in order. One credit frees the slot from two
            // iterations ago while the other slot stays available to the consumer.
            if (tile >= kKimiSlotCount) {
                CrossCoreWaitFlag<2, PIPE_S>(kKimiTileConsumed);
            }
            KimiProjectPrefillTiles<RankCount, HasPadding>(
                input + row * inputSize * sizeof(bfloat16_t),
                weight + column * inputSize * sizeof(bfloat16_t), symmetricData + slot * slotBytes,
                rows, shardRows, inputSize, HasPadding ? validInputRows - row : 0);
            KimiCubeFence<kKimiCubeBarrier>();
            CrossCoreSetFlag<2, PIPE_FIX>(kKimiLeftCubeOutputReady);
        }
        if ASCEND_IS_AIV {
            const uint64_t valid = row < outputRows ? outputRows - row : 0;
            const uint32_t validRows = valid < rows ? valid : rows;
            const auto tileOut = validRows ? output + row * kKimiHiddenSize * sizeof(bfloat16_t) : output;
            KimiReduceScatterPanel<true, kKimiLeftCubeOutputReady, kKimiPipelineReduceTiles,
                                   true, kKimiPipelinePanelWidth, kKimiPrefillPackedTileElems, RankCount>(
                meta, tileOut, rows, validRows, kKimiPipelinePanelWidth, column, rank, slot,
                slotBytes, readyOff, doneOff);
            if (tile + kKimiSlotCount < tiles) {
                // Publish the updated slot sequence before allowing the Cube
                // cores to overwrite scratch for the next interval.
                SyncAll<true>();
                CrossCoreSetFlag<2, PIPE_MTE3>(kKimiTileConsumed);
            }
        }
        if (panel + 1 == kKimiPipelinePanels) {
            row += rows;
        }
    }
}

__aicore__ inline void KimiZeroPaddedOutput(GM_ADDR output, uint64_t beginRow, uint64_t outputRows)
{
    constexpr uint32_t alignment = 32 / sizeof(half);
    constexpr uint32_t clearCapacity =
        ((kKimiMaxRankCount - 1) * kKimiHiddenSize / alignment + kKimiVectorCores - 1) /
        kKimiVectorCores * alignment;
    const uint32_t block = GetBlockIdx();
    const uint32_t units = (outputRows - beginRow) * kKimiHiddenSize / alignment;
    const uint32_t each = units / kKimiVectorCores;
    const uint32_t tail = units % kKimiVectorCores;
    const uint32_t count = (each + (block < tail ? 1 : 0)) * alignment;
    const uint32_t offset = (block * each + (block < tail ? block : tail)) * alignment;
    if (count == 0) {
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, clearCapacity * sizeof(half));
    auto zeros = scratch.Get<half>();
    Duplicate(zeros, static_cast<half>(0), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<half> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output) + beginRow * kKimiHiddenSize,
                           (outputRows - beginRow) * kKimiHiddenSize);
    DataCopy(result[offset], zeros, count);
    PipeBarrier<PIPE_ALL>();
}

#endif  // __CCE_AICORE__ && __NPU_ARCH__ == 3510

extern "C" __global__ __aicore__ void kimi_mm_reducescatter(
    GM_ADDR input, GM_ADDR fullWeight, GM_ADDR output, GM_ADDR symmetricData, GM_ADDR meta,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(KimiMmReducescatterTilingData);
#if defined(__CCE_AICORE__) && (__NPU_ARCH__ == 3510)
    GET_TILING_DATA(plan, tiling);
    const auto m = plan.m;
    const auto outputRows = plan.outputRows;
    const auto rank = plan.rank;
    const auto rankCount = plan.rankCount;
    const auto inputSize = plan.inputSize;
    const auto slotBytes = plan.slotBytes;
    const auto readyOff = plan.readyOff;
    const auto doneOff = plan.doneOff;
    const auto route = static_cast<KimiMixRoute>(plan.route);
    const auto policy = static_cast<KimiCubePolicy>(plan.policy);
    const auto leftWidth = plan.leftWidth;
    InitSocState();
    if (rankCount == 2) {
        KimiProjectPipeline<2>(input, fullWeight, symmetricData, meta, output, m / 2, outputRows,
                              rank, inputSize, slotBytes, readyOff, doneOff);
        return;
    }
    if (rankCount == 4) {
        KimiProjectPipeline<4>(input, fullWeight, symmetricData, meta, output, m / 4, outputRows,
                              rank, inputSize, slotBytes, readyOff, doneOff);
        return;
    }
    if (m > kKimiTileRows) {
        const uint64_t shardRows = (m + kKimiMaxRankCount - 1) / kKimiMaxRankCount;
        if (m % kKimiMaxRankCount == 0) {
            KimiProjectPipeline<kKimiMaxRankCount>(input, fullWeight, symmetricData, meta, output,
                shardRows, outputRows, rank, kKimiLocalInputSize, slotBytes, readyOff, doneOff);
        } else {
            // Partition the logical rows as if zero padding had been appended before RS.
            const uint64_t first = rank * shardRows;
            const uint64_t remaining = m > first ? m - first : 0;
            const uint64_t validRows = remaining < shardRows ? remaining : shardRows;
            const uint64_t rowsToReduce = outputRows < validRows ? outputRows : validRows;
            KimiProjectPipeline<kKimiMaxRankCount, true>(input, fullWeight, symmetricData, meta, output,
                shardRows, rowsToReduce, rank, kKimiLocalInputSize, slotBytes, readyOff, doneOff, m);
            if ASCEND_IS_AIV {
                if (outputRows > validRows) {
                    KimiZeroPaddedOutput(output, validRows, outputRows);
                }
            }
        }
        return;
    }
    const uint32_t rows = m / kKimiMaxRankCount;
    const bool directFull = route == KimiMixRoute::FullDirectUb;
    const uint32_t rightWidth = kKimiHiddenSize - leftWidth;
    if ASCEND_IS_AIC {
        if (directFull) {
            KimiProjectFull(input, fullWeight, symmetricData, m);
        } else {
            KimiProjectPanel(input, fullWeight, symmetricData, m, leftWidth, policy);
        }
        KimiCubeFence<kKimiCubeBarrier>();
        CrossCoreSetFlag<2, PIPE_FIX>(kKimiLeftCubeOutputReady);
        const uint32_t peer = GetBlockIdx();
        if (directFull && m <= 256 && peer < kKimiMaxRankCount && peer != rank) {
            auto* context = reinterpret_cast<__gm__ KimiMMReduceScatterComm*>(meta);
            const uint32_t seq = ReadSlotSequence(&context->slotSeq[0]) + 1;
            WritePeerFlag(context->peerPtrs[peer], ReadyFlagOffset(readyOff, 0, rank), seq);
        }
        if (!directFull) {
            const uint64_t rightWeightBytes = leftWidth * kKimiLocalInputSize * sizeof(bfloat16_t);
            KimiProjectPanel(input, fullWeight + rightWeightBytes, symmetricData + slotBytes,
                             m, rightWidth, policy);
            KimiCubeFence<kKimiRightCubeBarrier>();
            CrossCoreSetFlag<2, PIPE_FIX>(kKimiCubeOutputReady);
        }
    }
    if ASCEND_IS_AIV {
        if (directFull) {
            if (m > 512) {
                KimiReduceScatterPanel<true, kKimiLeftCubeOutputReady, kKimiPackedReduceTiles, true>(
                    meta, output, rows, outputRows, kKimiHiddenSize, 0, rank, 0, slotBytes, readyOff, doneOff);
            } else {
                KimiReduceSmallPacked(meta, output, rows, outputRows, rank, readyOff, doneOff);
            }
        } else {
            KimiReduceScatterPanel<true, kKimiLeftCubeOutputReady>(
                meta, output, rows, outputRows, leftWidth, 0, rank, 0, slotBytes, readyOff, doneOff);
            KimiReduceScatterPanel<true, kKimiCubeOutputReady>(
                meta, output, rows, outputRows, rightWidth, leftWidth, rank, 1, slotBytes, readyOff, doneOff);
        }
    }
#endif
}
