/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <cstdint>

#include "hc_post_pre_norm_config.h"
#include "kernel_operator.h"

#include "hc_post_pre_norm_base.h"

namespace HcPostPreNorm {

using namespace AscendC;

class KernelPostMix {
public:
    __aicore__ inline void Init(GM_ADDR attnOut, GM_ADDR residual, GM_ADDR attnPost, GM_ADDR attnComb, GM_ADDR attnPre,
        GM_ADDR newResidual, GM_ADDR mixedInput, uint32_t numRows, uint32_t hidden, uint32_t vectorCores, TPipe *pipe)
    {
        hidden_ = hidden;
        vectorCores_ = vectorCores;
        totalTiles_ = static_cast<uint64_t>(numRows) * kTilesPerRow;

        const uint64_t activationElements = static_cast<uint64_t>(numRows) * hidden;
        const uint64_t residualElements = activationElements * kRoutes;
        const uint64_t mixElements = static_cast<uint64_t>(numRows) * kRoutes;

        attnOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOut), activationElements);
        residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual), residualElements);
        attnPostGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attnPost), mixElements);
        attnCombGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attnComb), mixElements * kRoutes);
        attnPreGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attnPre), mixElements);
        newResidualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(newResidual), residualElements);
        mixedInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mixedInput), activationElements);

        pipe->InitBuffer(inputQueue_, 2, (kRoutes + 1) * kTileElements * sizeof(bfloat16_t));
        pipe->InitBuffer(outputQueue_, 2, (kRoutes + 1) * kTileElements * sizeof(bfloat16_t));
        pipe->InitBuffer(fp32InputBuf_, (kRoutes + 1) * kTileElements * sizeof(float));
        pipe->InitBuffer(accumulatorBuf_, kRoutes * kTileElements * sizeof(float));
        pipe->InitBuffer(productsBuf_, kRoutes * kTileElements * sizeof(float) + kBankOffset);
        pipe->InitBuffer(weightsQueue_, 2, (kRoutes + 2) * BLOCK_SIZE);
        pipe->InitBuffer(broadcastBuf_, (kRoutes + 2) * REPEAT_SIZE);
    }

    __aicore__ inline void Process()
    {
        // Give each AIV consecutive tiles so all tiles of a row can reuse the same weights.
        const uint64_t block = GetBlockIdx();
        const uint64_t perCore = (totalTiles_ + vectorCores_ - 1) / vectorCores_;
        const uint64_t first = block * perCore;
        const uint64_t end = first + perCore < totalTiles_ ? first + perCore : totalTiles_;
        if (first >= end) {
            return;
        }

        CopyInTile(first);
        uint64_t tile = first;
        while (tile < end) {
            const uint64_t token = tile / kTilesPerRow;
            const uint64_t rowEnd = (token + 1) * kTilesPerRow;
            auto weights = LoadWeights(token);
            for (; tile < rowEnd && tile < end; ++tile) {
                // Prefetch activations across rows without replacing the current broadcast weights.
                if (tile + 1 < end) {
                    CopyInTile(tile + 1);
                }
                ComputeTile(weights);
                CopyOutTile(tile);
            }
            weightsQueue_.FreeTensor(weights);
        }
    }

private:
    static constexpr uint32_t kRoutes = kHcMult;
    static constexpr uint32_t kTileElements = 1024;
    static constexpr uint32_t kTilesPerRow = kHiddenSize / kTileElements;
    static constexpr uint32_t kFp32BlockElements = BLOCK_SIZE / sizeof(float);
    static constexpr uint32_t kRepeatElements = REPEAT_SIZE / sizeof(float);
    static constexpr uint32_t kBankOffset = 256;
    static_assert(kHiddenSize % kTileElements == 0 && kTileElements % kRepeatElements == 0);

    __aicore__ inline LocalTensor<float> LoadWeights(uint64_t token)
    {
        const uint64_t offset = token * kRoutes;
        auto weights = weightsQueue_.AllocTensor<float>();
        auto broadcast = broadcastBuf_.Get<float>();
        // CopyIn pads each four-element row to one UB block for Brcb.
        CopyIn(attnPreGm_[offset], weights, 1, kRoutes);
        CopyIn(attnPostGm_[offset], weights[kFp32BlockElements], 1, kRoutes);
        CopyIn(attnCombGm_[offset * kRoutes], weights[2 * kFp32BlockElements], kRoutes, kRoutes);
        weightsQueue_.EnQue(weights);
        auto ready = weightsQueue_.DeQue<float>();
        for (uint32_t i = 0; i < kRoutes + 2; ++i) {
            Brcb(broadcast[i * kRepeatElements], ready[i * kFp32BlockElements], 1,
                {DEFAULT_BLOCK_STRIDE, DEFAULT_REPEAT_STRIDE});
        }
        PipeBarrier<PIPE_V>();
        return ready;
    }

    __aicore__ inline void BroadcastMul(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> weights)
    {
        const BinaryRepeatParams params = {1, 1, 0, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, 0};
        for (uint32_t route = 0; route < kRoutes; ++route) {
            Mul(dst[route * kTileElements], src, weights[route * kFp32BlockElements], kRepeatElements,
                kTileElements / kRepeatElements, params);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInTile(uint64_t tile)
    {
        const uint64_t token = tile / kTilesPerRow;
        const uint32_t col = static_cast<uint32_t>(tile % kTilesPerRow) * kTileElements;
        auto input = inputQueue_.AllocTensor<bfloat16_t>();
        CopyIn(attnOutGm_[token * hidden_ + col], input, 1, kTileElements);
        CopyIn(residualGm_[token * kRoutes * hidden_ + col], input[kTileElements], kRoutes, kTileElements,
            hidden_ - kTileElements);
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void ComputeTile(const LocalTensor<float> &weights)
    {
        constexpr uint32_t count = kTileElements;
        auto fp32Input = fp32InputBuf_.Get<float>();
        auto accumulator = accumulatorBuf_.Get<float>();
        auto products = productsBuf_.Get<float>()[kBankOffset / sizeof(float)];
        auto broadcast = broadcastBuf_.Get<float>();

        auto bf16Input = inputQueue_.DeQue<bfloat16_t>();
        Cast(fp32Input, bf16Input, RoundMode::CAST_NONE, (kRoutes + 1) * count);
        inputQueue_.FreeTensor(bf16Input);
        PipeBarrier<PIPE_V>();

        BroadcastMul(accumulator, fp32Input, broadcast[kRepeatElements]);
        // comb is indexed by [input route, output route].
        for (uint32_t src = 0; src < kRoutes; ++src) {
            BroadcastMul(products, fp32Input[(src + 1) * count], broadcast[(src + 2) * kRepeatElements]);
            Add(accumulator, accumulator, products, kRoutes * count);
            PipeBarrier<PIPE_V>();
        }

        // Pre consumes the same BF16 residual that is written to GM.
        auto updated = outputQueue_.AllocTensor<bfloat16_t>();
        Cast(updated, accumulator, RoundMode::CAST_RINT, kRoutes * count);
        PipeBarrier<PIPE_V>();
        ProcessYHc4(updated[kRoutes * count], updated, weights, broadcast, fp32Input, accumulator, 1, count,
            /*needBrc=*/false);
        outputQueue_.EnQue(updated);
    }

    __aicore__ inline void CopyOutTile(uint64_t tile)
    {
        const uint64_t token = tile / kTilesPerRow;
        const uint32_t col = static_cast<uint32_t>(tile % kTilesPerRow) * kTileElements;
        auto output = outputQueue_.DeQue<bfloat16_t>();
        CopyOut(output, newResidualGm_[token * kRoutes * hidden_ + col], kRoutes, kTileElements,
            hidden_ - kTileElements);
        CopyOut(output[kRoutes * kTileElements], mixedInputGm_[token * hidden_ + col], 1, kTileElements);
        outputQueue_.FreeTensor(output);
    }

    uint32_t hidden_ = 0;
    uint32_t vectorCores_ = 0;
    uint64_t totalTiles_ = 0;

    GlobalTensor<bfloat16_t> attnOutGm_;
    GlobalTensor<bfloat16_t> residualGm_;
    GlobalTensor<float> attnPostGm_;
    GlobalTensor<float> attnCombGm_;
    GlobalTensor<float> attnPreGm_;
    GlobalTensor<bfloat16_t> newResidualGm_;
    GlobalTensor<bfloat16_t> mixedInputGm_;

    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TQue<QuePosition::VECIN, 1> weightsQueue_;
    TBuf<TPosition::VECCALC> fp32InputBuf_;
    TBuf<TPosition::VECCALC> accumulatorBuf_;
    TBuf<TPosition::VECCALC> productsBuf_;
    TBuf<TPosition::VECCALC> broadcastBuf_;
};

}  // namespace HcPostPreNorm
