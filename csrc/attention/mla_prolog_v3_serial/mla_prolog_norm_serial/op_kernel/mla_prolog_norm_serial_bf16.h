#pragma once
#include "kernel_operator.h"
#include "mla_prolog_norm_serial_bf16_tiling_data.h"
#include "mla_prolog_norm_serial_const.h"

using namespace AscendC;
using namespace MlaPrologNormSerialBf16;

namespace mla_prolog_bf16 {
using namespace mla_prolog_norm_serial_const;
constexpr uint32_t ROPE_INPUT_BUFFER_COUNT = 3;

template <bool APPLY_ROPE, uint32_t CACHE_MODE>
class KernelMlaPrologNormSerialBf16 {
    static constexpr bool PAGED = (CACHE_MODE == CACHE_MODE_PAGED);
    static constexpr bool BSND = (CACHE_MODE == CACHE_MODE_BSND);

public:
    __aicore__ inline void Init(GM_ADDR mmDown, GM_ADDR gammaCq, GM_ADDR gammaCkv,
                                GM_ADDR ropeSin, GM_ADDR ropeCos,
                                GM_ADDR cacheIndex, GM_ADDR kvCache,
                                GM_ADDR krCache, GM_ADDR cq, const MlaPrologNormSerialBf16TilingData *td,
                                TPipe *pipe)
    {
        (void)ropeSin;
        (void)ropeCos;
        (void)cacheIndex;
        td_ = td;
        pipe_ = pipe;
        normWidth_ = td_->hcq + td_->hckv;
        downRowWidth_ = normWidth_ + td_->dr;
        ropeHalf_ = td_->dr / 2u;
        ropeMask_ = td_->dr < FP32_PER_REPEAT ? td_->dr : FP32_PER_REPEAT;
        ropeRepeats_ = static_cast<uint16_t>((td_->dr + FP32_PER_REPEAT - 1u) / FP32_PER_REPEAT);
        pagedContig_ = (td_->kvStride0 == td_->kvTokenStride * td_->blockSize) &&
                       (td_->krStride0 == td_->krTokenStride * td_->blockSize);
        bsndContig_ = (td_->kvStride0 == td_->kvTokenStride * td_->seqSize) &&
                      (td_->krStride0 == td_->krTokenStride * td_->seqSize);

        downGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mmDown));
        gammaCqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gammaCq));
        gammaCkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gammaCkv));
        if constexpr (APPLY_ROPE) {
            sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeSin));
            cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeCos));
        }
        if constexpr (PAGED) {
            indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cacheIndex));
        }
        kvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kvCache));
        krGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(krCache));
        cqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cq));

        pipe_->InitBuffer(dqQueue_, DOUBLE_BUFFER_NUM, td_->hcq * sizeof(bfloat16_t));
        pipe_->InitBuffer(dkvQueue_, DOUBLE_BUFFER_NUM, td_->hckv * sizeof(bfloat16_t));
        if constexpr (PAGED) {
            pipe_->InitBuffer(indexQueue_, DOUBLE_BUFFER_NUM, UB_BLOCK_BYTES);
        }
        pipe_->InitBuffer(cqQueue_, DOUBLE_BUFFER_NUM, td_->hcq * sizeof(bfloat16_t));
        pipe_->InitBuffer(kvQueue_, DOUBLE_BUFFER_NUM, td_->hckv * sizeof(bfloat16_t));
        if (td_->dr != 0) {
            if constexpr (APPLY_ROPE) {
                pipe_->InitBuffer(ropeInQueue_, DOUBLE_BUFFER_NUM,
                                      ROPE_INPUT_BUFFER_COUNT * td_->dr * sizeof(bfloat16_t));
                pipe_->InitBuffer(krOutQueue_, DOUBLE_BUFFER_NUM, td_->dr * sizeof(bfloat16_t));
                pipe_->InitBuffer(krBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(sinBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(cosBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(ropeBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(ropeTmpBuf_, td_->dr * sizeof(float));
            } else {
                pipe_->InitBuffer(krCopyQueue_, DOUBLE_BUFFER_NUM, td_->dr * sizeof(bfloat16_t));
            }
        }
        pipe_->InitBuffer(gammaCqHalfBuf_, td_->hcq * sizeof(bfloat16_t));
        pipe_->InitBuffer(gammaCkvHalfBuf_, td_->hckv * sizeof(bfloat16_t));
        pipe_->InitBuffer(gammaCqBuf_, td_->hcq * sizeof(float));
        pipe_->InitBuffer(gammaCkvBuf_, td_->hckv * sizeof(float));
        pipe_->InitBuffer(dqBuf_, td_->hcq * sizeof(float));
        pipe_->InitBuffer(dkvBuf_, td_->hckv * sizeof(float));
        const uint32_t reduceWidth = td_->hcq > td_->hckv ? td_->hcq : td_->hckv;
        pipe_->InitBuffer(squareBuf_, reduceWidth * sizeof(float));
        pipe_->InitBuffer(reduceBuf_, reduceWidth * sizeof(float));
        pipe_->InitBuffer(onesBuf_, FP32_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, FP32_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(brcbRstdBuf_, NORM_SECTION_COUNT * FP32_PER_REPEAT * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        if (blockIdx >= td_->totalTokens) {
            return;
        }
        LoadGamma();
        for (uint32_t token = blockIdx; token < td_->totalTokens; token += blockNum) {
            CopyIn(token);
            int64_t slot = Compute(token);
            CopyOut(token, slot);
        }
    }

private:
    __aicore__ inline void LoadGamma()
    {
        auto gammaCqHalf = gammaCqHalfBuf_.Get<bfloat16_t>();
        auto gammaCkvHalf = gammaCkvHalfBuf_.Get<bfloat16_t>();
        DataCopy(gammaCqHalf, gammaCqGm_, td_->hcq);
        DataCopy(gammaCkvHalf, gammaCkvGm_, td_->hckv);
        const auto gammaReady = static_cast<event_t>(pipe_->FetchEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(gammaReady);
        WaitFlag<HardEvent::MTE2_V>(gammaReady);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(gammaReady);

        auto gammaCq = gammaCqBuf_.Get<float>();
        auto gammaCkv = gammaCkvBuf_.Get<float>();
        Cast(gammaCq, gammaCqHalf, RoundMode::CAST_NONE, td_->hcq);
        Cast(gammaCkv, gammaCkvHalf, RoundMode::CAST_NONE, td_->hckv);
        if (td_->qcQrScale != 1.0f) {
            Muls(gammaCq, gammaCq, td_->qcQrScale, td_->hcq);
        }
        if (td_->kcScale != 1.0f) {
            Muls(gammaCkv, gammaCkv, td_->kcScale, td_->hckv);
        }
        Duplicate(onesBuf_.Get<float>(), 1.0f, FP32_PER_REPEAT);
        Duplicate(rstdBuf_.Get<float>(), 1.0f, FP32_PER_REPEAT);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyIn(uint32_t token)
    {
        auto dq = dqQueue_.AllocTensor<bfloat16_t>();
        auto dkv = dkvQueue_.AllocTensor<bfloat16_t>();
        const uint64_t downOffset = static_cast<uint64_t>(token) * downRowWidth_;
        DataCopy(dq, downGm_[downOffset], td_->hcq);
        DataCopy(dkv, downGm_[downOffset + td_->hcq], td_->hckv);
        dqQueue_.EnQue(dq);
        dkvQueue_.EnQue(dkv);
        if (td_->dr != 0) {
            if constexpr (APPLY_ROPE) {
                auto ropeIn = ropeInQueue_.AllocTensor<bfloat16_t>();
                DataCopy(ropeIn, downGm_[downOffset + normWidth_], td_->dr);
                DataCopy(ropeIn[td_->dr], sinGm_[static_cast<uint64_t>(token) * td_->dr], td_->dr);
                DataCopy(ropeIn[2u * td_->dr], cosGm_[static_cast<uint64_t>(token) * td_->dr], td_->dr);
                ropeInQueue_.EnQue(ropeIn);
            } else {
                auto krCopy = krCopyQueue_.AllocTensor<bfloat16_t>();
                DataCopy(krCopy, downGm_[downOffset + normWidth_], td_->dr);
                krCopyQueue_.EnQue(krCopy);
            }
        }
        if constexpr (PAGED) {
            auto index = indexQueue_.AllocTensor<int64_t>();
            DataCopyPad(index, indexGm_[token], {1, sizeof(int64_t), 0, 0}, {false, 0, 0, 0});
            indexQueue_.EnQue(index);
        }
    }

    __aicore__ inline void MulBroadcastScalar(LocalTensor<float> &value,
                                              const LocalTensor<float> &brcbScalar,
                                              uint32_t width)
    {
        // One vector instruction accepts at most 255 repeats, so wide rows need chunking.
        const BinaryRepeatParams broadcast{
            1, 1, 0, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, 0};
        uint32_t offset = 0;
        uint32_t leftRepeats = width / FP32_PER_REPEAT;
        while (leftRepeats > 0) {
            const uint8_t reps = static_cast<uint8_t>(
                leftRepeats > MAX_VECTOR_REPEATS ? MAX_VECTOR_REPEATS : leftRepeats);
            Mul<float, true>(value[offset], value[offset], brcbScalar, FP32_PER_REPEAT, reps, broadcast);
            offset += static_cast<uint32_t>(reps) * FP32_PER_REPEAT;
            leftRepeats -= reps;
        }
        const uint32_t rem = width % FP32_PER_REPEAT;
        if (rem > 0) {
            Mul<float, true>(value[offset], value[offset], brcbScalar, static_cast<uint64_t>(rem), 1, broadcast);
        }
    }

    __aicore__ inline void ComputeKrRope()
    {
        auto ropeIn = ropeInQueue_.DeQue<bfloat16_t>();
        auto krOut = krOutQueue_.AllocTensor<bfloat16_t>();

        auto krF32 = krBuf_.Get<float>();
        auto sinF32 = sinBuf_.Get<float>();
        auto cosF32 = cosBuf_.Get<float>();
        auto ropeF32 = ropeBuf_.Get<float>();
        auto tmpF32 = ropeTmpBuf_.Get<float>();

        Cast(krF32, ropeIn, RoundMode::CAST_NONE, td_->dr);
        Cast(sinF32, ropeIn[td_->dr], RoundMode::CAST_NONE, td_->dr);
        Cast(cosF32, ropeIn[2u * td_->dr], RoundMode::CAST_NONE, td_->dr);
        PipeBarrier<PIPE_V>();

        uint64_t rsvdCnt = 0;
        GatherMask(ropeF32, krF32, static_cast<uint8_t>(GATHER_EVEN_ELEMENTS), true, ropeMask_,
                   GatherMaskParams(1, ropeRepeats_, BLOCKS_PER_REPEAT, 0), rsvdCnt);
        GatherMask(ropeF32[ropeHalf_], krF32, static_cast<uint8_t>(GATHER_ODD_ELEMENTS), true, ropeMask_,
                   GatherMaskParams(1, ropeRepeats_, BLOCKS_PER_REPEAT, 0), rsvdCnt);
        PipeBarrier<PIPE_V>();

        Mul(krF32, ropeF32, cosF32, ropeHalf_);
        Mul(tmpF32, ropeF32[ropeHalf_], sinF32, ropeHalf_);
        Sub(krF32, krF32, tmpF32, ropeHalf_);
        Mul(krF32[ropeHalf_], ropeF32[ropeHalf_], cosF32[ropeHalf_], ropeHalf_);
        Mul(tmpF32, ropeF32, sinF32[ropeHalf_], ropeHalf_);
        Add(krF32[ropeHalf_], krF32[ropeHalf_], tmpF32, ropeHalf_);
        Cast(krOut, krF32, RoundMode::CAST_RINT, td_->dr);

        krOutQueue_.EnQue(krOut);
        ropeInQueue_.FreeTensor(ropeIn);
    }

    __aicore__ inline int64_t Compute(uint32_t token)
    {
        auto dqInput = dqQueue_.DeQue<bfloat16_t>();
        auto dkvInput = dkvQueue_.DeQue<bfloat16_t>();
        auto dq = dqBuf_.Get<float>();
        auto dkv = dkvBuf_.Get<float>();
        auto square = squareBuf_.Get<float>();
        auto reduce = reduceBuf_.Get<float>();
        auto rstd = rstdBuf_.Get<float>();
        auto brcbRstd = brcbRstdBuf_.Get<float>();

        Cast(dq, dqInput, RoundMode::CAST_NONE, td_->hcq);
        Cast(dkv, dkvInput, RoundMode::CAST_NONE, td_->hckv);

        Mul(square, dq, dq, td_->hcq);
        ReduceSum<float, true>(rstd, square, reduce, td_->hcq);
        Mul(square, dkv, dkv, td_->hckv);
        ReduceSum<float, true>(rstd[FP32_PER_BLOCK], square, reduce, td_->hckv);

        // Pure-Vector rstd for both Q (block 0) and KV (block 1): zero V->S GetValue stalls.
        Muls(rstd, rstd, td_->reciprocalCq, FP32_PER_BLOCK);
        Muls(rstd[FP32_PER_BLOCK], rstd[FP32_PER_BLOCK], td_->reciprocalCkv, FP32_PER_BLOCK);
        Adds(rstd, rstd, td_->epsilonCq, FP32_PER_BLOCK);
        Adds(rstd[FP32_PER_BLOCK], rstd[FP32_PER_BLOCK], td_->epsilonCkv, FP32_PER_BLOCK);
        Sqrt(rstd, rstd, NORM_SECTION_COUNT * FP32_PER_BLOCK);
        Div(rstd, onesBuf_.Get<float>(), rstd, NORM_SECTION_COUNT * FP32_PER_BLOCK);
        Brcb(brcbRstd, rstd, NORM_SECTION_COUNT, BrcbRepeatParams(1, BLOCKS_PER_REPEAT));

        auto gammaCq = gammaCqBuf_.Get<float>();
        auto gammaCkv = gammaCkvBuf_.Get<float>();
        MulBroadcastScalar(dq, brcbRstd, td_->hcq);
        Mul(dq, dq, gammaCq, td_->hcq);
        MulBroadcastScalar(dkv, brcbRstd[FP32_PER_REPEAT], td_->hckv);
        Mul(dkv, dkv, gammaCkv, td_->hckv);

        auto cqOutput = cqQueue_.AllocTensor<bfloat16_t>();
        auto kvOutput = kvQueue_.AllocTensor<bfloat16_t>();
        Cast(cqOutput, dq, RoundMode::CAST_RINT, td_->hcq);
        Cast(kvOutput, dkv, RoundMode::CAST_RINT, td_->hckv);
        cqQueue_.EnQue(cqOutput);
        kvQueue_.EnQue(kvOutput);

        if constexpr (APPLY_ROPE) {
            if (td_->dr != 0) {
                ComputeKrRope();
            }
        }

        dqQueue_.FreeTensor(dqInput);
        dkvQueue_.FreeTensor(dkvInput);
        if constexpr (PAGED) {
            auto index = indexQueue_.DeQue<int64_t>();
            const int64_t slot = index.GetValue(0);
            indexQueue_.FreeTensor(index);
            return slot;
        }
        return static_cast<int64_t>(token);
    }

    __aicore__ inline void CopyOut(uint32_t token, int64_t slot)
    {
        auto cqOutput = cqQueue_.DeQue<bfloat16_t>();
        DataCopy(cqGm_[static_cast<uint64_t>(token) * td_->hcq], cqOutput, td_->hcq);
        cqQueue_.FreeTensor(cqOutput);
        if constexpr (PAGED) {
            if (slot < 0) {
                auto kvOutput = kvQueue_.DeQue<bfloat16_t>();
                kvQueue_.FreeTensor(kvOutput);
                if (td_->dr != 0) {
                    if constexpr (APPLY_ROPE) {
                        auto krOutput = krOutQueue_.DeQue<bfloat16_t>();
                        krOutQueue_.FreeTensor(krOutput);
                    } else {
                        auto krOutput = krCopyQueue_.DeQue<bfloat16_t>();
                        krCopyQueue_.FreeTensor(krOutput);
                    }
                }
                return;
            }
        }

        uint64_t kvOffset = 0;
        uint64_t krOffset = 0;
        if constexpr (PAGED) {
            if (pagedContig_) {
                kvOffset = static_cast<uint64_t>(slot) * td_->kvTokenStride;
                krOffset = static_cast<uint64_t>(slot) * td_->krTokenStride;
            } else {
                const int64_t block = slot / td_->blockSize;
                const int64_t within = slot % td_->blockSize;
                kvOffset = static_cast<uint64_t>(block) * td_->kvStride0 +
                           static_cast<uint64_t>(within) * td_->kvTokenStride;
                krOffset = static_cast<uint64_t>(block) * td_->krStride0 +
                           static_cast<uint64_t>(within) * td_->krTokenStride;
            }
        } else if constexpr (BSND) {
            if (bsndContig_) {
                kvOffset = static_cast<uint64_t>(token) * td_->kvTokenStride;
                krOffset = static_cast<uint64_t>(token) * td_->krTokenStride;
            } else {
                const uint32_t batch = token / td_->seqSize;
                const uint32_t seq = token % td_->seqSize;
                kvOffset = static_cast<uint64_t>(batch) * td_->kvStride0 + seq * td_->kvTokenStride;
                krOffset = static_cast<uint64_t>(batch) * td_->krStride0 + seq * td_->krTokenStride;
            }
        } else {
            kvOffset = static_cast<uint64_t>(token) * td_->kvStride0;
            krOffset = static_cast<uint64_t>(token) * td_->krTokenStride;
        }
        auto kvOutput = kvQueue_.DeQue<bfloat16_t>();
        DataCopy(kvGm_[kvOffset], kvOutput, td_->hckv);
        kvQueue_.FreeTensor(kvOutput);
        if (td_->dr != 0) {
            if constexpr (APPLY_ROPE) {
                auto krOutput = krOutQueue_.DeQue<bfloat16_t>();
                DataCopy(krGm_[krOffset], krOutput, td_->dr);
                krOutQueue_.FreeTensor(krOutput);
            } else {
                auto krOutput = krCopyQueue_.DeQue<bfloat16_t>();
                DataCopy(krGm_[krOffset], krOutput, td_->dr);
                krCopyQueue_.FreeTensor(krOutput);
            }
        }
    }

    const MlaPrologNormSerialBf16TilingData *td_;
    TPipe *pipe_;
    uint32_t normWidth_{0};
    uint32_t downRowWidth_{0};
    uint32_t ropeHalf_{0};
    uint32_t ropeMask_{0};
    uint16_t ropeRepeats_{0};
    bool pagedContig_{false};
    bool bsndContig_{false};
    GlobalTensor<bfloat16_t> downGm_, gammaCqGm_, gammaCkvGm_, sinGm_, cosGm_, kvGm_, krGm_, cqGm_;
    GlobalTensor<int64_t> indexGm_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> dqQueue_, dkvQueue_, indexQueue_, ropeInQueue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER_NUM> cqQueue_, kvQueue_, krOutQueue_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, DOUBLE_BUFFER_NUM> krCopyQueue_;
    TBuf<TPosition::VECCALC> gammaCqHalfBuf_, gammaCkvHalfBuf_, gammaCqBuf_, gammaCkvBuf_;
    TBuf<TPosition::VECCALC> dqBuf_, dkvBuf_, squareBuf_, reduceBuf_, onesBuf_, rstdBuf_, brcbRstdBuf_;
    TBuf<TPosition::VECCALC> krBuf_, sinBuf_, cosBuf_, ropeBuf_, ropeTmpBuf_;
};
}
