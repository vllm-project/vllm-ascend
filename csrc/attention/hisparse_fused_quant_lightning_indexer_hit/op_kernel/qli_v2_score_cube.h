// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_SCORE_CUBE_H
#define VLLM_HISPARSE_QLIH_QLI_V2_SCORE_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matmul_intf.h"
#include "qli_v2_contract.h"
#include "qli_v2_sync.h"

namespace qlih {

class QliV2ScoreCube {
public:
    static constexpr AscendC::FixpipeConfig ROW_MAJOR_UB = {
        AscendC::CO2Layout::ROW_MAJOR, true};

    __aicore__ inline bool Init(
        AscendC::TPipe *pipe, const AscendC::LocalTensor<uint8_t> &resultArena,
        uint32_t heads, uint32_t queryTile, uint32_t keyStride,
        uint32_t blockTableWidth,
        const AscendC::GlobalTensor<fp8_e4m3fn_t> &query,
        const AscendC::GlobalTensor<fp8_e4m3fn_t> &key,
        const AscendC::GlobalTensor<int32_t> &blockTable)
    {
        if (heads == 0U || heads > VECTOR_U16_LANES || (heads & 7U) != 0U ||
            queryTile == 0U || queryTile > REQUEST_ROUTE_LIMIT ||
            (queryTile & 1U) != 0U) {
            return false;
        }
        heads_ = heads;
        mBase_ = heads * queryTile;
        keyStride_ = keyStride;
        blockTableWidth_ = blockTableWidth;
        resultArena_ = resultArena;
        queryGm_ = query;
        keyGm_ = key;
        blockTableGm_ = blockTable;
        queryL1Bytes_ = mBase_ * HEAD_DIM * sizeof(fp8_e4m3fn_t);
        pipe->InitBuffer(queryL1Buf_, 2U * queryL1Bytes_);
        pipe->InitBuffer(keyL1Buf_, KEY_PAIR_SLOTS * 2U * BLOCK_SIZE * HEAD_DIM *
            sizeof(fp8_e4m3fn_t));
        pipe->InitBuffer(queryL0Buf_, 2U * mBase_ * HEAD_DIM *
            sizeof(fp8_e4m3fn_t));
        pipe->InitBuffer(keyL0Buf_, 2U * BLOCK_SIZE * HEAD_DIM *
            sizeof(fp8_e4m3fn_t));
        pipe->InitBuffer(l0cBuf_, 2U * mBase_ * BLOCK_SIZE * sizeof(float));
        queryL1_ = queryL1Buf_.Get<fp8_e4m3fn_t>();
        keyL1_ = keyL1Buf_.Get<fp8_e4m3fn_t>();
        queryL0_ = queryL0Buf_.Get<fp8_e4m3fn_t>();
        keyL0_ = keyL0Buf_.Get<fp8_e4m3fn_t>();
        l0c_ = l0cBuf_.Get<float>();
        return true;
    }

    __aicore__ inline void AllocEvents()
    {
        AscendC::SetMMLayoutTransform(true);
        for (uint32_t slot = 0; slot < KEY_PAIR_SLOTS; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                static_cast<event_t>(EVENT_ID2 + slot));
        }
        for (uint32_t slot = 0; slot < 2U; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                static_cast<event_t>(EVENT_ID5 + slot));
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(
                static_cast<event_t>(EVENT_ID3 + slot));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(
                static_cast<event_t>(EVENT_ID2 + slot));
        }
    }

    __aicore__ inline void LoadQuery(uint64_t queryOffset, uint32_t rows)
    {
        const uint32_t alignment = MIX_AIV_PER_AIC * heads_;
        paddedRows_ = (rows + alignment - 1U) / alignment * alignment;
        // Load the query once into each of the alternating L0A buffers.
        queryLoads_ = 2;
        querySlot_ = queryCursor_ & 1U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
            static_cast<event_t>(EVENT_ID5 + querySlot_));
        AscendC::Nd2NzParams params;
        params.ndNum = 1U;
        params.nValue = rows;
        params.dValue = HEAD_DIM;
        params.srcDValue = HEAD_DIM;
        params.dstNzC0Stride = (paddedRows_ + AscendC::BLOCK_CUBE - 1U) / AscendC::BLOCK_CUBE * AscendC::BLOCK_CUBE;
        params.dstNzNStride = 1U;
        params.srcNdMatrixStride = 0U;
        params.dstNzMatrixStride = 0U;
        AscendC::DataCopy(queryL1_[querySlot_ * mBase_ * HEAD_DIM],
            queryGm_[queryOffset], params);
        const event_t queryReady = static_cast<event_t>(QUERY_READY_EVENT + querySlot_);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(queryReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(queryReady);
        ++queryCursor_;
    }

    __aicore__ inline void ReleaseQuery()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
            static_cast<event_t>(EVENT_ID5 + querySlot_));
    }

    __aicore__ inline void PrefetchKeyPair(
        uint32_t batch, uint32_t firstS2, uint32_t scanLength)
    {
        const uint32_t slot = keyWriteSlot_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
            static_cast<event_t>(EVENT_ID2 + slot));
        for (uint32_t page = 0; page < 2U; ++page) {
            const uint32_t s2 = firstS2 + page;
            if (s2 * BLOCK_SIZE >= scanLength) {
                continue;
            }
            uint32_t rows = scanLength - s2 * BLOCK_SIZE;
            if (rows > BLOCK_SIZE) {
                rows = BLOCK_SIZE;
            }
            const int32_t physical = blockTableGm_.GetValue(
                batch * blockTableWidth_ + s2);
            AscendC::Nd2NzParams params;
            params.ndNum = 1U;
            params.nValue = rows;
            params.dValue = HEAD_DIM;
            params.srcDValue = HEAD_DIM;
            params.dstNzC0Stride = 2U * BLOCK_SIZE;
            params.dstNzNStride = 1U;
            params.srcNdMatrixStride = 0U;
            params.dstNzMatrixStride = 0U;
            const uint64_t slotBase = slot * 2U * BLOCK_SIZE * HEAD_DIM;
            AscendC::DataCopy(
                keyL1_[slotBase + page * BLOCK_SIZE * 32U],
                keyGm_[static_cast<uint64_t>(physical) * keyStride_], params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(
            static_cast<event_t>(KEY_READY_EVENT + slot));
        keyWriteSlot_ = NextKeySlot(slot);
    }

    __aicore__ inline void ReleaseKeyPair()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
            static_cast<event_t>(EVENT_ID2 + keyReadSlot_));
        keyReadSlot_ = NextKeySlot(keyReadSlot_);
    }

    __aicore__ inline void ComputeQK(
        uint32_t page, uint32_t keyRows, uint32_t resultSlot, bool firstPageInPair)
    {
        const uint32_t l0Slot = l0Cursor_ & 1U;
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(
            static_cast<event_t>(EVENT_ID3 + l0Slot));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
            static_cast<event_t>(EVENT_ID2 + l0Slot));

        if (queryLoads_) {
            AscendC::LoadData2DParamsV2 queryParams;
            queryParams.mStartPosition = 0U;
            queryParams.kStartPosition = 0U;
            queryParams.mStep = (paddedRows_ + AscendC::BLOCK_CUBE - 1U) / AscendC::BLOCK_CUBE;
            queryParams.kStep = HEAD_DIM / 32U;
            queryParams.srcStride = queryParams.mStep;
            queryParams.dstStride = queryParams.mStep;
            queryParams.ifTranspose = false;
            AscendC::LoadData(queryL0_[l0Slot * mBase_ * HEAD_DIM],
                queryL1_[querySlot_ * mBase_ * HEAD_DIM], queryParams);
            --queryLoads_;
        }

        AscendC::LoadData2DParamsV2 keyParams;
        keyParams.mStartPosition = page * (BLOCK_SIZE / AscendC::BLOCK_CUBE);
        keyParams.kStartPosition = 0U;
        keyParams.mStep = (keyRows + AscendC::BLOCK_CUBE - 1U) / AscendC::BLOCK_CUBE;
        keyParams.kStep = HEAD_DIM / 32U;
        keyParams.srcStride = 2U * BLOCK_SIZE / AscendC::BLOCK_CUBE;
        keyParams.dstStride = keyParams.mStep;
        keyParams.ifTranspose = false;
        // Only the K transfer depends on the pair's GM-to-L1 prefetch.
        if (firstPageInPair) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(
                static_cast<event_t>(KEY_READY_EVENT + keyReadSlot_));
        }
        AscendC::LoadData(keyL0_[l0Slot * BLOCK_SIZE * HEAD_DIM],
            keyL1_[keyReadSlot_ * 2U * BLOCK_SIZE * HEAD_DIM], keyParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);

        AscendC::MmadParams mmad;
        mmad.m = paddedRows_;
        mmad.n = keyRows;
        mmad.k = HEAD_DIM;
        mmad.cmatrixInitVal = true;
        mmad.cmatrixSource = false;
        AscendC::Mmad(l0c_[l0Slot * mBase_ * BLOCK_SIZE],
            queryL0_[l0Slot * mBase_ * HEAD_DIM],
            keyL0_[l0Slot * BLOCK_SIZE * HEAD_DIM], mmad);
        if ((mmad.m / CUBE_TILE_ROWS) * (mmad.n / CUBE_TILE_ROWS) < 10U) {
            if ASCEND_IS_AIC {
                AscendC::PipeBarrier<PIPE_M>();
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(
            static_cast<event_t>(EVENT_ID3 + l0Slot));
        // The previous pair can still be consumed during the matrix multiply.
        // Wait for both vectors only when Fixpipe is about to reuse their UB.
        AicConsumeFromBothAivs(resultSlot);
        Fixup(l0Slot, keyRows, resultSlot);
        ++l0Cursor_;
        AicPublishToBothAivs(2U + resultSlot);
    }

    __aicore__ inline void FreeEvents()
    {
        AscendC::SetMMLayoutTransform(false);
        for (uint32_t slot = 0; slot < KEY_PAIR_SLOTS; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                static_cast<event_t>(EVENT_ID2 + slot));
        }
        for (uint32_t slot = 0; slot < 2U; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                static_cast<event_t>(EVENT_ID5 + slot));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(
                static_cast<event_t>(EVENT_ID3 + slot));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                static_cast<event_t>(EVENT_ID2 + slot));
            AicConsumeFromBothAivs(slot);
        }
    }

private:
    static constexpr uint32_t KEY_PAIR_SLOTS = 3U;
    static constexpr event_t QUERY_READY_EVENT = EVENT_ID1;
    static constexpr event_t KEY_READY_EVENT = EVENT_ID3;

    __aicore__ static inline uint32_t NextKeySlot(uint32_t slot)
    {
        return slot + 1U == KEY_PAIR_SLOTS ? 0U : slot + 1U;
    }

    __aicore__ inline void Fixup(uint32_t l0Slot, uint32_t keyRows, uint32_t resultSlot)
    {
        const event_t l0cReady = static_cast<event_t>(EVENT_ID3 + l0Slot);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cReady);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cReady);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.mSize = paddedRows_;
        params.srcStride = paddedRows_;
        params.dstStride = VECTOR_U16_LANES;
        params.dualDstCtl = 1U;
        const uint32_t alignedN = (keyRows + 7U) / 8U * 8U;
        if (alignedN <= VECTOR_U32_LANES) {
            params.nSize = alignedN;
            params.params.ndNum = 1U;
            params.params.srcNdStride = 0U;
            params.params.dstNdStride = 0U;
        } else {
            params.nSize = VECTOR_U32_LANES;
            params.params.ndNum = 2U;
            params.params.srcNdStride =
                (paddedRows_ + CUBE_TILE_ROWS - 1U) / CUBE_TILE_ROWS * VECTOR_U32_LANES;
            params.params.dstNdStride = mBase_ * VECTOR_U32_LANES;
        }
        auto result = resultArena_.template ReinterpretCast<float>();
        AscendC::Fixpipe<float, float, ROW_MAJOR_UB>(
            result[resultSlot * VECTOR_U32_LANES],
            l0c_[l0Slot * mBase_ * BLOCK_SIZE], params);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(
            static_cast<event_t>(EVENT_ID2 + l0Slot));
    }

    AscendC::TBuf<AscendC::TPosition::A1> queryL1Buf_;
    AscendC::TBuf<AscendC::TPosition::B1> keyL1Buf_;
    AscendC::TBuf<AscendC::TPosition::A2> queryL0Buf_;
    AscendC::TBuf<AscendC::TPosition::B2> keyL0Buf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf_;
    AscendC::LocalTensor<fp8_e4m3fn_t> queryL1_;
    AscendC::LocalTensor<fp8_e4m3fn_t> keyL1_;
    AscendC::LocalTensor<fp8_e4m3fn_t> queryL0_;
    AscendC::LocalTensor<fp8_e4m3fn_t> keyL0_;
    AscendC::LocalTensor<float> l0c_;
    AscendC::LocalTensor<uint8_t> resultArena_;
    AscendC::GlobalTensor<fp8_e4m3fn_t> queryGm_;
    AscendC::GlobalTensor<fp8_e4m3fn_t> keyGm_;
    AscendC::GlobalTensor<int32_t> blockTableGm_;
    uint32_t heads_ = 0U;
    uint32_t mBase_ = 0U;
    uint32_t keyStride_ = 0U;
    uint32_t blockTableWidth_ = 0U;
    uint32_t queryL1Bytes_ = 0U;
    uint32_t paddedRows_ = 0U;
    uint32_t querySlot_ = 0U;
    uint32_t keyReadSlot_ = 0U;
    uint32_t keyWriteSlot_ = 0U;
    uint32_t queryLoads_ = 0U;
    uint32_t queryCursor_ = 0U;
    uint32_t l0Cursor_ = 0U;
};

} // namespace qlih

#endif
