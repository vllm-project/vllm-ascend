#include "kernel_operator.h"
#include "mla_prolog_qc_qr_split_tiling_data.h"

using namespace AscendC;
using namespace MlaPrologQcQrSplit;

namespace {
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t BF16_PER_BLOCK = 32 / sizeof(bfloat16_t);
constexpr uint32_t MAX_DMA_STRIDE = 65535;
constexpr uint32_t ROPE_HEAD_CHUNK = 8;
constexpr uint32_t ROPE_DIM_64 = 64;
constexpr uint32_t ROPE_HALF_32 = 32;

class KernelMlaPrologQcQrSplit {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR ropeSin, GM_ADDR ropeCos, GM_ADDR qc, GM_ADDR queryRope,
                                const MlaPrologQcQrSplitTilingData *td, TPipe *pipe)
    {
        td_ = td;
        pipe_ = pipe;
        doRope_ = (td_->doRope != 0) && (td_->dimRope != 0);
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
        qcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qc));
        qrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(queryRope));
        inputHeadWidth_ = td_->dimHead + td_->dimRope;
        inputTokenWidth_ = td_->numHeads * inputHeadWidth_;
        qcBlocks_ = static_cast<uint16_t>(td_->dimHead / BF16_PER_BLOCK);
        qrBlocks_ = static_cast<uint16_t>(td_->dimRope / BF16_PER_BLOCK);
        qcDstGap_ = td_->totalTokens > 0 ? static_cast<uint64_t>(td_->totalTokens - 1) * qcBlocks_ : 0;
        qcHeadStride_ = static_cast<uint64_t>(td_->totalTokens) * td_->dimHead;
        qrTokenWidth_ = static_cast<uint64_t>(td_->numHeads) * td_->dimRope;
        const uint32_t inputBytes = td_->tokenGroup * inputTokenWidth_ * sizeof(bfloat16_t);

        if (doRope_) {
            sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeSin));
            cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeCos));
            pipe_->InitBuffer(inputQueue_, DOUBLE_BUFFER_NUM, inputBytes);
            pipe_->InitBuffer(ropeInQueue_, DOUBLE_BUFFER_NUM, 2u * td_->tokenGroup * td_->dimRope * sizeof(bfloat16_t));
            pipe_->InitBuffer(qrOutQueue_, DOUBLE_BUFFER_NUM,
                              td_->tokenGroup * td_->numHeads * td_->dimRope * sizeof(bfloat16_t));
            const uint32_t scratchElems = (2u + 3u * ROPE_HEAD_CHUNK) * td_->dimRope;
            pipe_->InitBuffer(ropeWorkBuf_, scratchElems * sizeof(float));
        } else {
            pipe_->InitBuffer(directQueue_, DOUBLE_BUFFER_NUM, inputBytes);
        }
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockNum = GetBlockNum();
        if (doRope_) {
            for (uint32_t task = GetBlockIdx(); task < td_->totalTasks; task += blockNum) {
                const auto info = GetTask(task);
                CopyInRope(info);
                ComputeAndCopyOutRope(info);
            }
        } else {
            for (uint32_t task = GetBlockIdx(); task < td_->totalTasks; task += blockNum) {
                const auto info = GetTask(task);
                CopyInDirect(info);
                CopyOutDirect(info);
            }
        }
    }

private:
    struct TaskInfo {
        uint32_t tokenBase;
        uint32_t tokenCount;
    };

    __aicore__ inline TaskInfo GetTask(uint32_t task)
    {
        const uint32_t tokenBase = task * td_->tokenGroup;
        return {tokenBase, td_->totalTokens - tokenBase < td_->tokenGroup ?
                td_->totalTokens - tokenBase : td_->tokenGroup};
    }

    __aicore__ inline void CopyInDirect(const TaskInfo &info)
    {
        auto input = directQueue_.AllocTensor<bfloat16_t>();
        const uint64_t inputOffset = static_cast<uint64_t>(info.tokenBase) * inputTokenWidth_;
        const uint32_t inputCount = info.tokenCount * inputTokenWidth_;
        DataCopy(input, inputGm_[inputOffset], inputCount);
        directQueue_.EnQue(input);
    }

    __aicore__ inline void CopyOutDirect(const TaskInfo &info)
    {
        auto input = directQueue_.DeQue<bfloat16_t>();
        EmitQcCopyOut(input, info);
        if (qrBlocks_ != 0) {
            const uint64_t qrOffset = static_cast<uint64_t>(info.tokenBase) * qrTokenWidth_;
            DataCopy(qrGm_[qrOffset], input[td_->dimHead],
                     {static_cast<uint16_t>(info.tokenCount * td_->numHeads), qrBlocks_, qcBlocks_, 0});
        }
        directQueue_.FreeTensor(input);
    }

    __aicore__ inline void EmitQcCopyOut(const LocalTensor<bfloat16_t> &input, const TaskInfo &info)
    {
        for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
            const uint32_t token = info.tokenBase + localToken;
            const uint64_t qcOffset = static_cast<uint64_t>(token) * td_->dimHead;
            auto inputRow = input[localToken * inputTokenWidth_];
            if (qcDstGap_ <= MAX_DMA_STRIDE) {
                DataCopy(qcGm_[qcOffset], inputRow, {static_cast<uint16_t>(td_->numHeads), qcBlocks_,
                         qrBlocks_, static_cast<uint16_t>(qcDstGap_)});
            } else {
                for (uint32_t head = 0; head < td_->numHeads; ++head) {
                    DataCopy(qcGm_[qcOffset + head * qcHeadStride_], inputRow[head * inputHeadWidth_], td_->dimHead);
                }
            }
        }
    }

    __aicore__ inline void CopyInRope(const TaskInfo &info)
    {
        auto input = inputQueue_.AllocTensor<bfloat16_t>();
        const uint64_t inputOffset = static_cast<uint64_t>(info.tokenBase) * inputTokenWidth_;
        const uint32_t inputCount = info.tokenCount * inputTokenWidth_;
        DataCopy(input, inputGm_[inputOffset], inputCount);
        inputQueue_.EnQue(input);

        auto ropeIn = ropeInQueue_.AllocTensor<bfloat16_t>();
        const uint64_t ropeOffset = static_cast<uint64_t>(info.tokenBase) * td_->dimRope;
        const uint32_t ropeCount = info.tokenCount * td_->dimRope;
        const uint32_t cosSlotOffset = td_->tokenGroup * td_->dimRope;
        DataCopy(ropeIn, sinGm_[ropeOffset], ropeCount);
        DataCopy(ropeIn[cosSlotOffset], cosGm_[ropeOffset], ropeCount);
        ropeInQueue_.EnQue(ropeIn);
    }

    __aicore__ inline void ComputeAndCopyOutRope(const TaskInfo &info)
    {
        auto input = inputQueue_.DeQue<bfloat16_t>();
        auto ropeIn = ropeInQueue_.DeQue<bfloat16_t>();
        auto sinIn = ropeIn;
        auto cosIn = ropeIn[td_->tokenGroup * td_->dimRope];
        auto qrOut = qrOutQueue_.AllocTensor<bfloat16_t>();

        // Start MTE3 qc copy-out concurrently with PIPE_V qr RoPE compute
        const auto qcStart = static_cast<event_t>(pipe_->FetchEventID<HardEvent::V_MTE3>());
        SetFlag<HardEvent::V_MTE3>(qcStart);
        WaitFlag<HardEvent::V_MTE3>(qcStart);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(qcStart);
        EmitQcCopyOut(input, info);

        auto work = ropeWorkBuf_.Get<float>();
        const uint32_t dr = td_->dimRope;
        const uint32_t half = dr / 2;
        auto sinF32 = work;
        auto cosF32 = sinF32[dr];
        auto qrF32 = cosF32[dr];
        auto evenF32 = qrF32[ROPE_HEAD_CHUNK * dr];
        auto oddF32 = evenF32[ROPE_HEAD_CHUNK * half];
        auto tmpF32 = oddF32[ROPE_HEAD_CHUNK * half];

        const uint32_t inputHeadBlocks = inputHeadWidth_ / BF16_PER_BLOCK;
        const bool fastDim64 = (dr == ROPE_DIM_64) && (inputHeadBlocks <= 255u);
        uint64_t rsvdCnt = 0;

        for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
            auto inputRow = input[localToken * inputTokenWidth_];
            Cast(sinF32, sinIn[localToken * dr], RoundMode::CAST_NONE, dr);
            Cast(cosF32, cosIn[localToken * dr], RoundMode::CAST_NONE, dr);
            PipeBarrier<PIPE_V>();

            if (fastDim64) {
                const UnaryRepeatParams castQrIn{1, 1, 8, static_cast<uint8_t>(inputHeadBlocks)};
                const UnaryRepeatParams castQrOut{1, 1, 4, 8};
                const BinaryRepeatParams bcastToFull{1, 1, 1, 8, 4, 0};
                const BinaryRepeatParams bcastToHalf{1, 1, 1, 4, 4, 0};
                const BinaryRepeatParams combineHalf{1, 1, 1, 8, 8, 4};

                for (uint32_t hBase = 0; hBase < td_->numHeads; hBase += ROPE_HEAD_CHUNK) {
                    const uint32_t rem = td_->numHeads - hBase;
                    const uint8_t cnt = static_cast<uint8_t>(rem < ROPE_HEAD_CHUNK ? rem : ROPE_HEAD_CHUNK);

                    Cast<float, bfloat16_t, true>(qrF32, inputRow[hBase * inputHeadWidth_ + td_->dimHead],
                                                  RoundMode::CAST_NONE, ROPE_DIM_64, cnt, castQrIn);
                    PipeBarrier<PIPE_V>();
                    GatherMask(evenF32, qrF32, static_cast<uint8_t>(1), true, ROPE_DIM_64,
                               GatherMaskParams(1, static_cast<uint16_t>(cnt), 8, 0), rsvdCnt);
                    GatherMask(oddF32, qrF32, static_cast<uint8_t>(2), true, ROPE_DIM_64,
                               GatherMaskParams(1, static_cast<uint16_t>(cnt), 8, 0), rsvdCnt);
                    PipeBarrier<PIPE_V>();

                    Mul<float, true>(qrF32, evenF32, cosF32, ROPE_HALF_32, cnt, bcastToFull);
                    Mul<float, false>(tmpF32, oddF32, sinF32, ROPE_HALF_32, cnt, bcastToHalf);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(qrF32, qrF32, tmpF32, ROPE_HALF_32, cnt, combineHalf);
                    PipeBarrier<PIPE_V>();

                    Mul<float, false>(qrF32[ROPE_HALF_32], oddF32, cosF32[ROPE_HALF_32],
                                      ROPE_HALF_32, cnt, bcastToFull);
                    Mul<float, false>(tmpF32, evenF32, sinF32[ROPE_HALF_32], ROPE_HALF_32, cnt, bcastToHalf);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(qrF32[ROPE_HALF_32], qrF32[ROPE_HALF_32], tmpF32,
                                      ROPE_HALF_32, cnt, combineHalf);
                    PipeBarrier<PIPE_V>();

                    Cast<bfloat16_t, float, true>(qrOut[(localToken * td_->numHeads + hBase) * ROPE_DIM_64],
                                                  qrF32, RoundMode::CAST_RINT, ROPE_DIM_64, cnt, castQrOut);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                const uint32_t ropeMask = dr < 64u ? dr : 64u;
                const uint16_t ropeRepeats = static_cast<uint16_t>((dr + 63u) / 64u);
                for (uint32_t h = 0; h < td_->numHeads; ++h) {
                    Cast(qrF32, inputRow[h * inputHeadWidth_ + td_->dimHead], RoundMode::CAST_NONE, dr);
                    PipeBarrier<PIPE_V>();
                    GatherMask(evenF32, qrF32, static_cast<uint8_t>(1), true, ropeMask,
                               GatherMaskParams(1, ropeRepeats, 8, 0), rsvdCnt);
                    GatherMask(oddF32, qrF32, static_cast<uint8_t>(2), true, ropeMask,
                               GatherMaskParams(1, ropeRepeats, 8, 0), rsvdCnt);
                    PipeBarrier<PIPE_V>();

                    Mul(qrF32, evenF32, cosF32, half);
                    Mul(tmpF32, oddF32, sinF32, half);
                    PipeBarrier<PIPE_V>();
                    Sub(qrF32, qrF32, tmpF32, half);
                    PipeBarrier<PIPE_V>();

                    Mul(qrF32[half], oddF32, cosF32[half], half);
                    Mul(tmpF32, evenF32, sinF32[half], half);
                    PipeBarrier<PIPE_V>();
                    Add(qrF32[half], qrF32[half], tmpF32, half);
                    PipeBarrier<PIPE_V>();

                    Cast(qrOut[(localToken * td_->numHeads + h) * dr], qrF32, RoundMode::CAST_RINT, dr);
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        qrOutQueue_.EnQue(qrOut);
        ropeInQueue_.FreeTensor(ropeIn);

        auto qrReady = qrOutQueue_.DeQue<bfloat16_t>();
        const uint64_t qrOffset = static_cast<uint64_t>(info.tokenBase) * qrTokenWidth_;
        DataCopy(qrGm_[qrOffset], qrReady, static_cast<uint32_t>(info.tokenCount * qrTokenWidth_));
        qrOutQueue_.FreeTensor(qrReady);

        // Wait for MTE3 qc copy-out from `input` before freeing `input` back to MTE2
        const auto qcDone = static_cast<event_t>(pipe_->FetchEventID<HardEvent::MTE3_V>());
        SetFlag<HardEvent::MTE3_V>(qcDone);
        WaitFlag<HardEvent::MTE3_V>(qcDone);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(qcDone);
        inputQueue_.FreeTensor(input);
    }

    const MlaPrologQcQrSplitTilingData *td_;
    TPipe *pipe_;
    bool doRope_{false};
    uint32_t inputHeadWidth_{0};
    uint32_t inputTokenWidth_{0};
    uint16_t qcBlocks_{0};
    uint16_t qrBlocks_{0};
    uint64_t qcDstGap_{0};
    uint64_t qcHeadStride_{0};
    uint64_t qrTokenWidth_{0};
    GlobalTensor<bfloat16_t> inputGm_, sinGm_, cosGm_, qcGm_, qrGm_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, DOUBLE_BUFFER_NUM> directQueue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> inputQueue_, ropeInQueue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER_NUM> qrOutQueue_;
    TBuf<TPosition::VECCALC> ropeWorkBuf_;
};
}

extern "C" __global__ __aicore__ void mla_prolog_qc_qr_split(
    GM_ADDR mm_uq_qr, GM_ADDR rope_sin, GM_ADDR rope_cos, GM_ADDR qc, GM_ADDR query_rope,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(MlaPrologQcQrSplitTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    KernelMlaPrologQcQrSplit op;
    op.Init(mm_uq_qr, rope_sin, rope_cos, qc, query_rope, &tilingData, &pipe);
    op.Process();
}
