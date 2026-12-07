#pragma once
#include "kernel_operator.h"
#include "mla_prolog_norm_bf16_tiling_data.h"

using namespace AscendC;
using namespace MlaPrologNormBf16;

namespace mla_prolog_bf16 {
constexpr uint32_t SCALAR_BUFFER_ELEMS = 32;

class KernelMlaPrologNormBf16 {
public:
    __aicore__ inline void Init(GM_ADDR mmDown, GM_ADDR gammaCq, GM_ADDR gammaCkv,
                                GM_ADDR ropeSin, GM_ADDR ropeCos,
                                GM_ADDR cacheIndex, GM_ADDR kvCache,
                                GM_ADDR krCache, GM_ADDR cq, const MlaPrologNormBf16TilingData *td,
                                TPipe *pipe)
    {
        td_ = td;
        pipe_ = pipe;
        applyRope_ = (td_->doRope != 0) && (td_->dr != 0);
        downGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mmDown));
        gammaCqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gammaCq));
        gammaCkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gammaCkv));
        if (applyRope_) {
            sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeSin));
            cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ropeCos));
        }
        if (td_->cacheMode == 0) {
            indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cacheIndex));
        }
        kvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kvCache));
        krGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(krCache));
        cqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cq));

        pipe_->InitBuffer(dqQueue_, 1, td_->hcq * sizeof(bfloat16_t));
        pipe_->InitBuffer(dkvQueue_, 1, td_->hckv * sizeof(bfloat16_t));
        pipe_->InitBuffer(indexQueue_, 1, sizeof(int64_t));
        pipe_->InitBuffer(cqQueue_, 1, td_->hcq * sizeof(bfloat16_t));
        pipe_->InitBuffer(kvQueue_, 1, td_->hckv * sizeof(bfloat16_t));
        if (td_->dr != 0) {
            if (applyRope_) {
                pipe_->InitBuffer(ropeInQueue_, 1, 3 * td_->dr * sizeof(bfloat16_t));
                pipe_->InitBuffer(krOutQueue_, 1, td_->dr * sizeof(bfloat16_t));
                pipe_->InitBuffer(krBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(sinBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(cosBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(ropeBuf_, td_->dr * sizeof(float));
                pipe_->InitBuffer(ropeTmpBuf_, td_->dr * sizeof(float));
            } else {
                pipe_->InitBuffer(krCopyQueue_, 1, td_->dr * sizeof(bfloat16_t));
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
        pipe_->InitBuffer(sumBuf_, SCALAR_BUFFER_ELEMS * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (td_->totalTokens == 0) {
            return;
        }
        LoadGamma();
        for (uint32_t token = GetBlockIdx(); token < td_->totalTokens; token += GetBlockNum()) {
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
        Cast(gammaCqBuf_.Get<float>(), gammaCqHalf, RoundMode::CAST_NONE, td_->hcq);
        Cast(gammaCkvBuf_.Get<float>(), gammaCkvHalf, RoundMode::CAST_NONE, td_->hckv);
    }

    __aicore__ inline void CopyIn(uint32_t token)
    {
        auto dq = dqQueue_.AllocTensor<bfloat16_t>();
        auto dkv = dkvQueue_.AllocTensor<bfloat16_t>();
        const uint64_t downOffset = static_cast<uint64_t>(token) * (td_->hcq + td_->hckv + td_->dr);
        DataCopy(dq, downGm_[downOffset], td_->hcq);
        DataCopy(dkv, downGm_[downOffset + td_->hcq], td_->hckv);
        dqQueue_.EnQue(dq);
        dkvQueue_.EnQue(dkv);
        if (td_->dr != 0) {
            if (applyRope_) {
                auto ropeIn = ropeInQueue_.AllocTensor<bfloat16_t>();
                DataCopy(ropeIn, downGm_[downOffset + td_->hcq + td_->hckv], td_->dr);
                DataCopy(ropeIn[td_->dr], sinGm_[static_cast<uint64_t>(token) * td_->dr], td_->dr);
                DataCopy(ropeIn[2 * td_->dr], cosGm_[static_cast<uint64_t>(token) * td_->dr], td_->dr);
                ropeInQueue_.EnQue(ropeIn);
            } else {
                auto krCopy = krCopyQueue_.AllocTensor<bfloat16_t>();
                DataCopy(krCopy, downGm_[downOffset + td_->hcq + td_->hckv], td_->dr);
                krCopyQueue_.EnQue(krCopy);
            }
        }
        if (td_->cacheMode == 0) {
            auto index = indexQueue_.AllocTensor<int64_t>();
            DataCopyPad(index, indexGm_[token], {1, sizeof(int64_t), 0, 0}, {false, 0, 0, 0});
            indexQueue_.EnQue(index);
        }
    }

    __aicore__ inline void Normalize(uint32_t width, float reciprocal, float epsilon, float scale,
                                     LocalTensor<float> &value, LocalTensor<float> &gamma)
    {
        auto square = squareBuf_.Get<float>();
        auto reduce = reduceBuf_.Get<float>();
        auto sum = sumBuf_.Get<float>();
        Mul(square, value, value, width);
        ReduceSum<float, true>(sum, square, reduce, width);
        const float meanSquare = sum.GetValue(0) * reciprocal;
        const float rstd = 1.0f / sqrt(meanSquare + epsilon);
        Muls(value, value, rstd * scale, width);
        Mul(value, value, gamma, width);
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
        Cast(cosF32, ropeIn[2 * td_->dr], RoundMode::CAST_NONE, td_->dr);
        PipeBarrier<PIPE_V>();

        const uint32_t half = td_->dr / 2;
        const uint32_t ropeMask = td_->dr < 64 ? td_->dr : 64;
        const uint16_t ropeRepeats = static_cast<uint16_t>((td_->dr + 63) / 64);
        uint64_t rsvdCnt = 0;
        GatherMask(ropeF32, krF32, static_cast<uint8_t>(1), true, ropeMask,
                   GatherMaskParams(1, ropeRepeats, 8, 0), rsvdCnt);
        GatherMask(ropeF32[half], krF32, static_cast<uint8_t>(2), true, ropeMask,
                   GatherMaskParams(1, ropeRepeats, 8, 0), rsvdCnt);
        PipeBarrier<PIPE_V>();

        Mul(krF32, ropeF32, cosF32, half);
        Mul(tmpF32, ropeF32[half], sinF32, half);
        Sub(krF32, krF32, tmpF32, half);
        Mul(krF32[half], ropeF32[half], cosF32[half], half);
        Mul(tmpF32, ropeF32, sinF32[half], half);
        Add(krF32[half], krF32[half], tmpF32, half);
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
        Cast(dq, dqInput, RoundMode::CAST_NONE, td_->hcq);
        Cast(dkv, dkvInput, RoundMode::CAST_NONE, td_->hckv);
        auto gammaCq = gammaCqBuf_.Get<float>();
        auto gammaCkv = gammaCkvBuf_.Get<float>();
        Normalize(td_->hcq, td_->reciprocalCq, td_->epsilonCq, td_->qcQrScale, dq, gammaCq);
        Normalize(td_->hckv, td_->reciprocalCkv, td_->epsilonCkv, td_->kcScale, dkv, gammaCkv);

        auto cqOutput = cqQueue_.AllocTensor<bfloat16_t>();
        auto kvOutput = kvQueue_.AllocTensor<bfloat16_t>();
        Cast(cqOutput, dq, RoundMode::CAST_RINT, td_->hcq);
        Cast(kvOutput, dkv, RoundMode::CAST_RINT, td_->hckv);
        cqQueue_.EnQue(cqOutput);
        kvQueue_.EnQue(kvOutput);

        if (applyRope_) {
            ComputeKrRope();
        }

        dqQueue_.FreeTensor(dqInput);
        dkvQueue_.FreeTensor(dkvInput);
        if (td_->cacheMode == 0) {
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
        if (slot < 0 || static_cast<uint64_t>(slot) >= td_->cacheSlots) {
            auto kvOutput = kvQueue_.DeQue<bfloat16_t>();
            kvQueue_.FreeTensor(kvOutput);
            if (td_->dr != 0) {
                if (applyRope_) {
                    auto krOutput = krOutQueue_.DeQue<bfloat16_t>();
                    krOutQueue_.FreeTensor(krOutput);
                } else {
                    auto krOutput = krCopyQueue_.DeQue<bfloat16_t>();
                    krCopyQueue_.FreeTensor(krOutput);
                }
            }
            return;
        }

        uint64_t kvOffset = 0;
        uint64_t krOffset = 0;
        if (td_->cacheMode == 0) {
            const int64_t block = slot / td_->blockSize;
            const int64_t within = slot % td_->blockSize;
            kvOffset = static_cast<uint64_t>(block) * td_->kvStride0 +
                       static_cast<uint64_t>(within) * td_->kvTokenStride;
            krOffset = static_cast<uint64_t>(block) * td_->krStride0 +
                       static_cast<uint64_t>(within) * td_->krTokenStride;
        } else if (td_->cacheMode == 1) {
            const uint32_t batch = token / td_->seqSize;
            const uint32_t seq = token % td_->seqSize;
            kvOffset = static_cast<uint64_t>(batch) * td_->kvStride0 + seq * td_->kvTokenStride;
            krOffset = static_cast<uint64_t>(batch) * td_->krStride0 + seq * td_->krTokenStride;
        } else {
            kvOffset = static_cast<uint64_t>(token) * td_->kvStride0;
            krOffset = static_cast<uint64_t>(token) * td_->krTokenStride;
        }
        auto kvOutput = kvQueue_.DeQue<bfloat16_t>();
        DataCopy(kvGm_[kvOffset], kvOutput, td_->hckv);
        kvQueue_.FreeTensor(kvOutput);
        if (td_->dr != 0) {
            if (applyRope_) {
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

    const MlaPrologNormBf16TilingData *td_;
    TPipe *pipe_;
    bool applyRope_{false};
    GlobalTensor<bfloat16_t> downGm_, gammaCqGm_, gammaCkvGm_, sinGm_, cosGm_, kvGm_, krGm_, cqGm_;
    GlobalTensor<int64_t> indexGm_;
    TQue<TPosition::VECIN, 1> dqQueue_, dkvQueue_, indexQueue_, ropeInQueue_;
    TQue<TPosition::VECOUT, 1> cqQueue_, kvQueue_, krOutQueue_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> krCopyQueue_;
    TBuf<TPosition::VECCALC> gammaCqHalfBuf_, gammaCkvHalfBuf_, gammaCqBuf_, gammaCkvBuf_;
    TBuf<TPosition::VECCALC> dqBuf_, dkvBuf_, squareBuf_, reduceBuf_, sumBuf_;
    TBuf<TPosition::VECCALC> krBuf_, sinBuf_, cosBuf_, ropeBuf_, ropeTmpBuf_;
};
}
