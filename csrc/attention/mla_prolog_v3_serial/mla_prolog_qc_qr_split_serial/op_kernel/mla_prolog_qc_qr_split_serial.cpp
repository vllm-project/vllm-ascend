// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "kernel_operator.h"
#include "mla_prolog_qc_qr_split_serial_const.h"
#include "mla_prolog_qc_qr_split_serial_tiling_key.h"

using namespace AscendC;
using namespace MlaPrologQcQrSplitSerial;

namespace {
__aicore__ inline uint32_t AlignUpUbBlock(uint32_t bytes)
{
    return (bytes + UB_BLOCK_BYTES - 1u) & ~(UB_BLOCK_BYTES - 1u);
}

class KernelMlaPrologQcQrSplitSerial {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR ropeSin, GM_ADDR ropeCos,
                                GM_ADDR dequantScaleW, GM_ADDR dequantScaleX,
                                GM_ADDR qc, GM_ADDR queryRope,
                                const MlaPrologQcQrSplitSerialTilingData *td, TPipe *pipe)
    {
        (void)ropeSin;
        (void)ropeCos;
        (void)dequantScaleW;
        (void)dequantScaleX;
        td_ = td;
        pipe_ = pipe;
        const bool doRope = td_->doRope != 0 && td_->dimRope != 0;
        const bool doDequant = td_->doDequant != 0;
        qcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qc));
        qrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(queryRope));
        inputHeadWidth_ = td_->dimHead + td_->dimRope;
        inputTokenWidth_ = td_->numHeads * inputHeadWidth_;
        qcBlocks_ = static_cast<uint16_t>(td_->dimHead / BF16_PER_BLOCK);
        qrBlocks_ = static_cast<uint16_t>(td_->dimRope / BF16_PER_BLOCK);
        qcDstGap_ = td_->totalTokens > 0 ? static_cast<uint64_t>(td_->totalTokens - 1) * qcBlocks_ : 0;
        qcHeadStride_ = static_cast<uint64_t>(td_->totalTokens) * td_->dimHead;
        qrTokenWidth_ = static_cast<uint64_t>(td_->numHeads) * td_->dimRope;
        inputHeadBlocks_ = inputHeadWidth_ / BF16_PER_BLOCK;
        ropeHalf_ = td_->dimRope / 2u;
        ropeCosSlotOffset_ = td_->tokenGroup * td_->dimRope;
        fastDim64_ = td_->dimRope == FAST_ROPE_DIM && inputHeadBlocks_ <= MAX_VECTOR_REPEATS;

        if (doDequant) {
            inputI32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input));
            scaleWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dequantScaleW));
            scaleXGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dequantScaleX));
            const uint32_t chunkElems = td_->headChunk * inputHeadWidth_;
            pipe_->InitBuffer(inputQueue_, DOUBLE_BUFFER_NUM, td_->tokenGroup * chunkElems * sizeof(int32_t));
            pipe_->InitBuffer(scaleXQueue_, DOUBLE_BUFFER_NUM, AlignUpUbBlock(td_->tokenGroup * sizeof(float)));
            pipe_->InitBuffer(deqOutQueue_, DEQUANT_OUT_BUFFER_NUM,
                              td_->tokenGroup * chunkElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(scaleWBuf_, chunkElems * sizeof(float));
            pipe_->InitBuffer(f32WorkBuf_, chunkElems * sizeof(float));
            pipe_->InitBuffer(brcbScaleXBuf_, MAX_DEQUANT_TOKEN_GROUP * FP32_PER_BLOCK * sizeof(float));
            hasScaleW_ = false;
        } else {
            inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
            const uint32_t inputBytes = td_->tokenGroup * inputTokenWidth_ * sizeof(bfloat16_t);
            if (doRope) {
                sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeSin));
                cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeCos));
                pipe_->InitBuffer(inputQueue_, DOUBLE_BUFFER_NUM, inputBytes);
                pipe_->InitBuffer(ropeInQueue_, DOUBLE_BUFFER_NUM,
                                  ROPE_TRIG_BUFFER_COUNT * td_->tokenGroup * td_->dimRope * sizeof(bfloat16_t));
                pipe_->InitBuffer(qrOutQueue_, DOUBLE_BUFFER_NUM,
                                  td_->tokenGroup * td_->numHeads * td_->dimRope * sizeof(bfloat16_t));
                const uint32_t scratchElems =
                    (ROPE_TRIG_BUFFER_COUNT + ROPE_WORK_BUFFERS_PER_HEAD * ROPE_HEAD_CHUNK) * td_->dimRope;
                pipe_->InitBuffer(ropeWorkBuf_, scratchElems * sizeof(float));
            } else {
                pipe_->InitBuffer(directQueue_, DOUBLE_BUFFER_NUM, inputBytes);
            }
        }
    }

    __aicore__ inline void ProcessDirect()
    {
        const uint32_t blockNum = GetBlockNum();
        for (uint32_t task = GetBlockIdx(); task < td_->totalTasks; task += blockNum) {
            const auto info = GetTask(task);
            auto input = directQueue_.AllocTensor<bfloat16_t>();
            const uint64_t inputOffset = static_cast<uint64_t>(info.tokenBase) * inputTokenWidth_;
            DataCopy(input, inputGm_[inputOffset], info.tokenCount * inputTokenWidth_);
            directQueue_.EnQue(input);

            auto inputReady = directQueue_.DeQue<bfloat16_t>();
            EmitQcCopyOut(inputReady, info);
            if (qrBlocks_ != 0) {
                const uint64_t qrOffset = static_cast<uint64_t>(info.tokenBase) * qrTokenWidth_;
                DataCopy(qrGm_[qrOffset], inputReady[td_->dimHead],
                         {static_cast<uint16_t>(info.tokenCount * td_->numHeads), qrBlocks_, qcBlocks_, 0});
            }
            directQueue_.FreeTensor(inputReady);
        }
    }

    __aicore__ inline void ProcessRope()
    {
        const uint32_t blockNum = GetBlockNum();
        for (uint32_t task = GetBlockIdx(); task < td_->totalTasks; task += blockNum) {
            const auto info = GetTask(task);
            CopyInRope(info);
            ComputeAndCopyOutRope(info);
        }
    }

    __aicore__ inline void ProcessDequant()
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const uint32_t baseTasks = td_->totalTasks / blockNum;
        const uint32_t remTasks = td_->totalTasks % blockNum;
        const uint32_t coreTasks = baseTasks + (blockIdx < remTasks ? 1u : 0u);
        if (coreTasks == 0) {
            return;
        }
        const uint32_t startTask = blockIdx * baseTasks + (blockIdx < remTasks ? blockIdx : remTasks);
        const uint32_t endTask = startTask + coreTasks;

        // Tasks are ordered (hChunk outer, tTask inner) so each core loads scaleW once per head chunk.
        uint32_t cur = startTask;
        while (cur < endTask) {
            const uint32_t hChunk = cur / td_->tokenTasks;
            const uint32_t chunkEndTask = (hChunk + 1u) * td_->tokenTasks;
            const uint32_t segEnd = chunkEndTask < endTask ? chunkEndTask : endTask;
            const uint32_t headBase = hChunk * td_->headChunk;
            const uint32_t remHeads = td_->numHeads - headBase;
            const uint32_t curHeads = remHeads < td_->headChunk ? remHeads : td_->headChunk;
            const uint32_t curElems = curHeads * inputHeadWidth_;
            const uint16_t curI32Blocks = static_cast<uint16_t>(curElems / I32_PER_BLOCK);
            const uint16_t curI32SrcStride = static_cast<uint16_t>((inputTokenWidth_ - curElems) / I32_PER_BLOCK);
            const uint64_t headBaseQcOffset = static_cast<uint64_t>(headBase) * qcHeadStride_;
            const uint64_t headBaseInOffset = static_cast<uint64_t>(headBase) * inputHeadWidth_;
            const bool fullHeads = (curHeads == td_->numHeads);
            LoadScaleW(headBase, curElems);

            const uint32_t startTTask = cur - hChunk * td_->tokenTasks;
            uint32_t tokenBase = startTTask * td_->tokenGroup;
            for (uint32_t task = cur; task < segEnd; ++task, tokenBase += td_->tokenGroup) {
                const uint32_t remTokens = td_->totalTokens - tokenBase;
                const uint32_t tokenCount = remTokens < td_->tokenGroup ? remTokens : td_->tokenGroup;
                const DequantTaskInfo info{
                    tokenBase, tokenCount, headBase, curHeads, curElems,
                    curI32Blocks, curI32SrcStride, headBaseQcOffset, headBaseInOffset, fullHeads};
                CopyInDequant(info);
                ComputeDequant(info);
                CopyOutDequant(info);
            }
            cur = segEnd;
        }
    }

private:
    struct TaskInfo {
        uint32_t tokenBase;
        uint32_t tokenCount;
    };

    struct DequantTaskInfo {
        uint32_t tokenBase;
        uint32_t tokenCount;
        uint32_t headBase;
        uint32_t headCount;
        uint32_t curElems;
        uint16_t curI32Blocks;
        uint16_t curI32SrcStride;
        uint64_t headBaseQcOffset;
        uint64_t headBaseInOffset;
        bool fullHeads;
    };

    __aicore__ inline TaskInfo GetTask(uint32_t task)
    {
        const uint32_t tokenBase = task * td_->tokenGroup;
        return {tokenBase, td_->totalTokens - tokenBase < td_->tokenGroup ?
                td_->totalTokens - tokenBase : td_->tokenGroup};
    }

    __aicore__ inline void LoadScaleW(uint32_t headBase, uint32_t curElems)
    {
        if (hasScaleW_) {
            const auto swFree = static_cast<event_t>(pipe_->FetchEventID<HardEvent::V_MTE2>());
            SetFlag<HardEvent::V_MTE2>(swFree);
            WaitFlag<HardEvent::V_MTE2>(swFree);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(swFree);
        }
        auto scaleW = scaleWBuf_.Get<float>();
        DataCopy(scaleW, scaleWGm_[static_cast<uint64_t>(headBase) * inputHeadWidth_], curElems);
        const auto swReady = static_cast<event_t>(pipe_->FetchEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(swReady);
        WaitFlag<HardEvent::MTE2_V>(swReady);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(swReady);
        hasScaleW_ = true;
    }

    __aicore__ inline void CopyInDequant(const DequantTaskInfo &info)
    {
        auto input = inputQueue_.AllocTensor<int32_t>();
        const uint64_t baseOffset = static_cast<uint64_t>(info.tokenBase) * inputTokenWidth_ + info.headBaseInOffset;
        if (info.fullHeads) {
            DataCopy(input, inputI32Gm_[baseOffset], info.tokenCount * info.curElems);
        } else {
            DataCopyParams params;
            params.blockCount = static_cast<uint16_t>(info.tokenCount);
            params.blockLen = info.curI32Blocks;
            params.srcStride = info.curI32SrcStride;
            params.dstStride = 0;
            DataCopy(input, inputI32Gm_[baseOffset], params);
        }
        inputQueue_.EnQue(input);

        auto sx = scaleXQueue_.AllocTensor<float>();
        DataCopyPad(sx, scaleXGm_[info.tokenBase],
                    {1, static_cast<uint32_t>(info.tokenCount * sizeof(float)), 0, 0, 0},
                    {false, 0, 0, 0});
        scaleXQueue_.EnQue(sx);
    }

    __aicore__ inline void ComputeDequant(const DequantTaskInfo &info)
    {
        auto input = inputQueue_.DeQue<int32_t>();
        auto sx = scaleXQueue_.DeQue<float>();
        auto out = deqOutQueue_.AllocTensor<bfloat16_t>();
        auto scaleW = scaleWBuf_.Get<float>();
        auto f32Work = f32WorkBuf_.Get<float>();
        const uint32_t curElems = info.curElems;

        const bool useVectorScale = curElems % FP32_PER_REPEAT == 0 &&
                                    curElems <= MAX_VECTOR_REPEATS * FP32_PER_REPEAT &&
                                    info.tokenCount <= MAX_DEQUANT_TOKEN_GROUP;
        if (useVectorScale) {
            // Broadcasting scales on PIPE_V avoids scalar reads and lets MTE2, V and MTE3 overlap.
            auto brcbSx = brcbScaleXBuf_.Get<float>();
            const uint8_t brcbReps = static_cast<uint8_t>(
                (info.tokenCount + FP32_PER_BLOCK - 1) / FP32_PER_BLOCK);
            Brcb(brcbSx, sx, brcbReps, BrcbRepeatParams(1, BLOCKS_PER_REPEAT));
            PipeBarrier<PIPE_V>();
            const uint8_t vecReps = static_cast<uint8_t>(curElems / FP32_PER_REPEAT);
            const UnaryRepeatParams contiguous{1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
            const UnaryRepeatParams castOut{1, 1, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
            const BinaryRepeatParams multiply{
                1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
            const BinaryRepeatParams broadcast{1, 1, 0, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, 0};
            SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
            for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
                auto inputRow = input[localToken * curElems];
                auto outRow = out[localToken * curElems];
                Cast<float, int32_t, false>(f32Work, inputRow, RoundMode::CAST_RINT,
                                            FP32_PER_REPEAT, vecReps, contiguous);
                PipeBarrier<PIPE_V>();
                Mul<float, false>(f32Work, f32Work, scaleW, FP32_PER_REPEAT, vecReps, multiply);
                PipeBarrier<PIPE_V>();
                Mul<float, false>(f32Work, f32Work, brcbSx[localToken * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, vecReps, broadcast);
                PipeBarrier<PIPE_V>();
                Cast<bfloat16_t, float, false>(outRow, f32Work, RoundMode::CAST_RINT,
                                               FP32_PER_REPEAT, vecReps, castOut);
                PipeBarrier<PIPE_V>();
            }
        } else {
            const auto sxReady = static_cast<event_t>(pipe_->FetchEventID<HardEvent::V_S>());
            SetFlag<HardEvent::V_S>(sxReady);
            WaitFlag<HardEvent::V_S>(sxReady);
            pipe_->ReleaseEventID<HardEvent::V_S>(sxReady);
            for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
                const float tokenScale = sx.GetValue(localToken);
                auto inputRow = input[localToken * curElems];
                auto outRow = out[localToken * curElems];
                Cast(f32Work, inputRow, RoundMode::CAST_RINT, curElems);
                PipeBarrier<PIPE_V>();
                Mul(f32Work, f32Work, scaleW, curElems);
                PipeBarrier<PIPE_V>();
                Muls(f32Work, f32Work, tokenScale, curElems);
                PipeBarrier<PIPE_V>();
                Cast(outRow, f32Work, RoundMode::CAST_RINT, curElems);
                PipeBarrier<PIPE_V>();
            }
            const auto sxDone = static_cast<event_t>(pipe_->FetchEventID<HardEvent::S_V>());
            SetFlag<HardEvent::S_V>(sxDone);
            WaitFlag<HardEvent::S_V>(sxDone);
            pipe_->ReleaseEventID<HardEvent::S_V>(sxDone);
        }

        deqOutQueue_.EnQue(out);
        scaleXQueue_.FreeTensor(sx);
        inputQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOutDequant(const DequantTaskInfo &info)
    {
        auto out = deqOutQueue_.DeQue<bfloat16_t>();
        const uint32_t curElems = info.curElems;

        // Emit qc: [numHeads, totalTokens, dimHead]
        for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
            const uint32_t token = info.tokenBase + localToken;
            const uint64_t qcOffset = info.headBaseQcOffset + static_cast<uint64_t>(token) * td_->dimHead;
            auto outRow = out[localToken * curElems];
            if (qcDstGap_ <= MAX_DMA_STRIDE) {
                DataCopy(qcGm_[qcOffset], outRow, {static_cast<uint16_t>(info.headCount), qcBlocks_,
                         qrBlocks_, static_cast<uint16_t>(qcDstGap_)});
            } else {
                for (uint32_t h = 0; h < info.headCount; ++h) {
                    DataCopy(qcGm_[qcOffset + h * qcHeadStride_], outRow[h * inputHeadWidth_], td_->dimHead);
                }
            }
        }

        // Emit qr: [totalTokens, numHeads, dimRope]
        if (qrBlocks_ != 0) {
            if (info.fullHeads) {
                const uint64_t qrOffset = static_cast<uint64_t>(info.tokenBase) * qrTokenWidth_;
                DataCopy(qrGm_[qrOffset], out[td_->dimHead],
                         {static_cast<uint16_t>(info.tokenCount * info.headCount), qrBlocks_, qcBlocks_, 0});
            } else {
                for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
                    const uint32_t token = info.tokenBase + localToken;
                    const uint64_t qrOffset = static_cast<uint64_t>(token) * qrTokenWidth_ +
                                              static_cast<uint64_t>(info.headBase) * td_->dimRope;
                    auto outRow = out[localToken * curElems];
                    DataCopy(qrGm_[qrOffset], outRow[td_->dimHead],
                             {static_cast<uint16_t>(info.headCount), qrBlocks_, qcBlocks_, 0});
                }
            }
        }

        deqOutQueue_.FreeTensor(out);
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
        DataCopy(ropeIn, sinGm_[ropeOffset], ropeCount);
        DataCopy(ropeIn[ropeCosSlotOffset_], cosGm_[ropeOffset], ropeCount);
        ropeInQueue_.EnQue(ropeIn);
    }

    __aicore__ inline void ComputeAndCopyOutRope(const TaskInfo &info)
    {
        auto input = inputQueue_.DeQue<bfloat16_t>();
        auto ropeIn = ropeInQueue_.DeQue<bfloat16_t>();
        auto sinIn = ropeIn;
        auto cosIn = ropeIn[ropeCosSlotOffset_];
        auto qrOut = qrOutQueue_.AllocTensor<bfloat16_t>();

        // Start MTE3 qc copy-out concurrently with PIPE_V qr RoPE compute
        const auto qcStart = static_cast<event_t>(pipe_->FetchEventID<HardEvent::V_MTE3>());
        SetFlag<HardEvent::V_MTE3>(qcStart);
        WaitFlag<HardEvent::V_MTE3>(qcStart);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(qcStart);
        EmitQcCopyOut(input, info);

        auto work = ropeWorkBuf_.Get<float>();
        const uint32_t dr = td_->dimRope;
        const uint32_t half = ropeHalf_;
        auto sinF32 = work;
        auto cosF32 = sinF32[dr];
        auto qrF32 = cosF32[dr];
        auto evenF32 = qrF32[ROPE_HEAD_CHUNK * dr];
        auto oddF32 = evenF32[ROPE_HEAD_CHUNK * half];
        auto tmpF32 = oddF32[ROPE_HEAD_CHUNK * half];

        uint64_t rsvdCnt = 0;

        for (uint32_t localToken = 0; localToken < info.tokenCount; ++localToken) {
            auto inputRow = input[localToken * inputTokenWidth_];
            Cast(sinF32, sinIn[localToken * dr], RoundMode::CAST_NONE, dr);
            Cast(cosF32, cosIn[localToken * dr], RoundMode::CAST_NONE, dr);
            PipeBarrier<PIPE_V>();

            if (fastDim64_) {
                const UnaryRepeatParams castQrIn{
                    1, 1, CONTIGUOUS_REPEAT_STRIDE, static_cast<uint8_t>(inputHeadBlocks_)};
                const UnaryRepeatParams castQrOut{1, 1, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
                const BinaryRepeatParams bcastToFull{1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CAST_REPEAT_STRIDE, 0};
                const BinaryRepeatParams bcastToHalf{1, 1, 1, CAST_REPEAT_STRIDE, CAST_REPEAT_STRIDE, 0};
                const BinaryRepeatParams combineHalf{
                    1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, CAST_REPEAT_STRIDE};

                for (uint32_t hBase = 0; hBase < td_->numHeads; hBase += ROPE_HEAD_CHUNK) {
                    const uint32_t rem = td_->numHeads - hBase;
                    const uint8_t cnt = static_cast<uint8_t>(rem < ROPE_HEAD_CHUNK ? rem : ROPE_HEAD_CHUNK);

                    Cast<float, bfloat16_t, true>(qrF32, inputRow[hBase * inputHeadWidth_ + td_->dimHead],
                                                  RoundMode::CAST_NONE, FAST_ROPE_DIM, cnt, castQrIn);
                    PipeBarrier<PIPE_V>();
                    GatherMask(evenF32, qrF32, static_cast<uint8_t>(GATHER_EVEN_ELEMENTS), true, FAST_ROPE_DIM,
                               GatherMaskParams(1, static_cast<uint16_t>(cnt), BLOCKS_PER_REPEAT, 0), rsvdCnt);
                    GatherMask(oddF32, qrF32, static_cast<uint8_t>(GATHER_ODD_ELEMENTS), true, FAST_ROPE_DIM,
                               GatherMaskParams(1, static_cast<uint16_t>(cnt), BLOCKS_PER_REPEAT, 0), rsvdCnt);
                    PipeBarrier<PIPE_V>();

                    Mul<float, true>(qrF32, evenF32, cosF32, FAST_ROPE_HALF_DIM, cnt, bcastToFull);
                    Mul<float, false>(tmpF32, oddF32, sinF32, FAST_ROPE_HALF_DIM, cnt, bcastToHalf);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(qrF32, qrF32, tmpF32, FAST_ROPE_HALF_DIM, cnt, combineHalf);
                    PipeBarrier<PIPE_V>();

                    Mul<float, false>(qrF32[FAST_ROPE_HALF_DIM], oddF32, cosF32[FAST_ROPE_HALF_DIM],
                                      FAST_ROPE_HALF_DIM, cnt, bcastToFull);
                    Mul<float, false>(tmpF32, evenF32, sinF32[FAST_ROPE_HALF_DIM], FAST_ROPE_HALF_DIM, cnt, bcastToHalf);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(qrF32[FAST_ROPE_HALF_DIM], qrF32[FAST_ROPE_HALF_DIM], tmpF32,
                                      FAST_ROPE_HALF_DIM, cnt, combineHalf);
                    PipeBarrier<PIPE_V>();

                    Cast<bfloat16_t, float, true>(qrOut[(localToken * td_->numHeads + hBase) * FAST_ROPE_DIM],
                                                  qrF32, RoundMode::CAST_RINT, FAST_ROPE_DIM, cnt, castQrOut);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                const uint32_t ropeMask = dr < FP32_PER_REPEAT ? dr : FP32_PER_REPEAT;
                const uint16_t ropeRepeats = static_cast<uint16_t>(
                    (dr + FP32_PER_REPEAT - 1) / FP32_PER_REPEAT);
                for (uint32_t h = 0; h < td_->numHeads; ++h) {
                    Cast(qrF32, inputRow[h * inputHeadWidth_ + td_->dimHead], RoundMode::CAST_NONE, dr);
                    PipeBarrier<PIPE_V>();
                    GatherMask(evenF32, qrF32, static_cast<uint8_t>(GATHER_EVEN_ELEMENTS), true, ropeMask,
                               GatherMaskParams(1, ropeRepeats, BLOCKS_PER_REPEAT, 0), rsvdCnt);
                    GatherMask(oddF32, qrF32, static_cast<uint8_t>(GATHER_ODD_ELEMENTS), true, ropeMask,
                               GatherMaskParams(1, ropeRepeats, BLOCKS_PER_REPEAT, 0), rsvdCnt);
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

    const MlaPrologQcQrSplitSerialTilingData *td_{nullptr};
    TPipe *pipe_{nullptr};
    bool hasScaleW_{false};
    uint32_t inputHeadWidth_{0};
    uint32_t inputTokenWidth_{0};
    uint32_t inputHeadBlocks_{0};
    uint32_t ropeHalf_{0};
    uint32_t ropeCosSlotOffset_{0};
    bool fastDim64_{false};
    uint16_t qcBlocks_{0};
    uint16_t qrBlocks_{0};
    uint64_t qcDstGap_{0};
    uint64_t qcHeadStride_{0};
    uint64_t qrTokenWidth_{0};
    GlobalTensor<bfloat16_t> inputGm_, sinGm_, cosGm_, qcGm_, qrGm_;
    GlobalTensor<int32_t> inputI32Gm_;
    GlobalTensor<float> scaleWGm_, scaleXGm_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, DOUBLE_BUFFER_NUM> directQueue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> inputQueue_, ropeInQueue_, scaleXQueue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER_NUM> qrOutQueue_;
    TQue<TPosition::VECOUT, DEQUANT_OUT_BUFFER_NUM> deqOutQueue_;
    TBuf<TPosition::VECCALC> ropeWorkBuf_, scaleWBuf_, f32WorkBuf_, brcbScaleXBuf_;
};
} // namespace

extern "C" __global__ __aicore__ void mla_prolog_qc_qr_split_serial(
    GM_ADDR mm_uq_qr, GM_ADDR rope_sin, GM_ADDR rope_cos,
    GM_ADDR dequant_scale_w, GM_ADDR dequant_scale_x,
    GM_ADDR qc, GM_ADDR query_rope,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    KernelMlaPrologQcQrSplitSerial op;
    op.Init(mm_uq_qr, rope_sin, rope_cos, dequant_scale_w, dequant_scale_x, qc, query_rope, &tilingData, &pipe);
    if (TILING_KEY_IS(MLA_QCQR_SERIAL_TK_INT32_DEQUANT_DIRECT)) {
        op.ProcessDequant();
    } else if (TILING_KEY_IS(MLA_QCQR_SERIAL_TK_BF16_ROPE)) {
        op.ProcessRope();
    } else if (TILING_KEY_IS(MLA_QCQR_SERIAL_TK_BF16_DIRECT)) {
        op.ProcessDirect();
    }
}
