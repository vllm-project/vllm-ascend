/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <cstdint>

#include "hc_post_pre_norm_config.h"
#include "kernel_operator.h"

#include "hc_post_pre_norm_base.h"
#if __has_include("../../rms_norm_cast/op_kernel/rms_norm_cast.h")
#include "../../rms_norm_cast/op_kernel/rms_norm_cast.h"
#else
#include "../rms_norm_cast/rms_norm_cast.h"
#endif

namespace HcPostPreNorm {

using namespace AscendC;

template <bool FuseNorm, bool WriteFp32>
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
        if constexpr (!FuseNorm) {
            mixedInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mixedInput), activationElements);
        }

        pipe->InitBuffer(inputQueue_, 2, kBf16RowBytes);
        pipe->InitBuffer(outputQueue_, 2, FuseNorm ? kResidualTileBytes : kBf16RowBytes);
        pipe->InitBuffer(fp32InputBuf_, kFp32RowBytes);
        pipe->InitBuffer(accumulatorBuf_, FuseNorm ? kFp32RowBytes : kRoutes * kTileElements * sizeof(float));
        pipe->InitBuffer(productsBuf_, kProductsBytes);
        pipe->InitBuffer(weightsQueue_, 2, kWeightsBytes);
        pipe->InitBuffer(broadcastBuf_, kBroadcastBytes);
    }

    __aicore__ inline void InitNorm(GM_ADDR weight, GM_ADDR y, GM_ADDR yFp32, float invHidden, float eps, TPipe *pipe)
    {
        invHidden_ = invHidden;
        eps_ = eps;
        const uint64_t elements = totalTiles_ * kTileElements;
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), elements);
        pipe->InitBuffer(yQueue_, 2, kBf16RowBytes);
        if constexpr (WriteFp32) {
            yFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(yFp32), elements);
            pipe->InitBuffer(routerQueue_, 2, kFp32RowBytes);
        }

        // One input slot fits gamma exactly. Keep the converted weight across rows on this AIV.
        pipe->InitBuffer(gammaBuf_, kFp32RowBytes);
        GlobalTensor<bfloat16_t> gamma;
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight), kHiddenSize);
        auto input = inputQueue_.AllocTensor<bfloat16_t>();
        CopyIn(gamma, input, 1, kHiddenSize);
        inputQueue_.EnQue(input);
        auto ready = inputQueue_.DeQue<bfloat16_t>();
        Cast(gammaBuf_.Get<float>(), ready, RoundMode::CAST_NONE, kHiddenSize);
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(ready);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        uint64_t first;
        uint64_t end;
        if constexpr (FuseNorm) {
            // Distribute whole rows evenly, including the remainder, without splitting a reduction.
            const uint64_t rows = totalTiles_ / kTilesPerRow;
            first = (rows * block / vectorCores_) * kTilesPerRow;
            end = (rows * (block + 1) / vectorCores_) * kTilesPerRow;
        } else {
            const uint64_t perCore = (totalTiles_ + vectorCores_ - 1) / vectorCores_;
            first = block * perCore;
            end = first + perCore < totalTiles_ ? first + perCore : totalTiles_;
        }
        if (first >= end) {
            return;
        }

        CopyInTile(first);
        uint64_t tile = first;
        while (tile < end) {
            const uint64_t token = tile / kTilesPerRow;
            const uint64_t rowEnd = (token + 1) * kTilesPerRow;
            auto weights = LoadWeights(token);
            LocalTensor<bfloat16_t> row;
            if constexpr (FuseNorm) {
                row = yQueue_.AllocTensor<bfloat16_t>();
            }
            for (; tile < rowEnd && tile < end; ++tile) {
                // Prefetch activations across rows without replacing the current broadcast weights.
                if (tile + 1 < end) {
                    CopyInTile(tile + 1);
                }
                ComputeTile(weights, row, static_cast<uint32_t>(tile % kTilesPerRow) * kTileElements);
                CopyOutTile(tile);
            }
            weightsQueue_.FreeTensor(weights);
            if constexpr (FuseNorm) {
                NormalizeAndStore(row, token);
            }
        }
    }

private:
    static constexpr uint32_t kRoutes = kHcMult;
    static constexpr uint32_t kFp32BlockElements = BLOCK_SIZE / sizeof(float);
    static constexpr uint32_t kRepeatElements = REPEAT_SIZE / sizeof(float);
    static_assert((kRoutes + 1) * kTileElements == kHiddenSize);
    static_assert(kWeightsBytes == (kRoutes + 2) * BLOCK_SIZE && kBroadcastBytes == (kRoutes + 2) * REPEAT_SIZE);
    static_assert(kBankOffset >= RmsNormCast::NUM_PER_REP_FP32 * sizeof(float));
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

    __aicore__ inline void ComputeTile(const LocalTensor<float> &weights, const LocalTensor<bfloat16_t> &row,
        uint32_t col)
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
        auto mixed = FuseNorm ? row[col] : updated[kRoutes * count];
        ProcessYHc4(mixed, updated, weights, broadcast, fp32Input, accumulator, 1, count,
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
        if constexpr (!FuseNorm) {
            CopyOut(output[kRoutes * kTileElements], mixedInputGm_[token * hidden_ + col], 1, kTileElements);
        }
        outputQueue_.FreeTensor(output);
    }

    __aicore__ inline void NormalizeAndStore(LocalTensor<bfloat16_t> row, uint64_t token)
    {
        // ProcessYHc4 leaves its BF16 cast pending. Reuse the tile scratch only after that cast completes.
        PipeBarrier<PIPE_V>();
        auto x = fp32InputBuf_.Get<float>();
        Cast(x, row, RoundMode::CAST_NONE, kHiddenSize);
        PipeBarrier<PIPE_V>();
        RmsNormCast::NormalizeRow(x, accumulatorBuf_.Get<float>(), productsBuf_.Get<float>(), kHiddenSize,
            invHidden_, eps_);
        Mul(x, x, gammaBuf_.Get<float>(), kHiddenSize);
        PipeBarrier<PIPE_V>();
        Cast(row, x, RoundMode::CAST_RINT, kHiddenSize);
        PipeBarrier<PIPE_V>();

        const uint64_t offset = token * kHiddenSize;
        if constexpr (WriteFp32) {
            // Match the router's widening of the rounded BF16 output.
            auto router = routerQueue_.AllocTensor<float>();
            Cast(router, row, RoundMode::CAST_NONE, kHiddenSize);
            PipeBarrier<PIPE_V>();
            routerQueue_.EnQue(router);
        }
        yQueue_.EnQue(row);
        auto y = yQueue_.DeQue<bfloat16_t>();
        CopyOut(y, yGm_[offset], 1, kHiddenSize);
        yQueue_.FreeTensor(y);
        if constexpr (WriteFp32) {
            auto router = routerQueue_.DeQue<float>();
            CopyOut(router, yFp32Gm_[offset], 1, kHiddenSize);
            routerQueue_.FreeTensor(router);
        }
    }

    float invHidden_ = 0;
    float eps_ = 0;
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
    GlobalTensor<bfloat16_t> yGm_;
    GlobalTensor<float> yFp32Gm_;

    TQue<QuePosition::VECOUT, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> routerQueue_;
    TBuf<TPosition::VECCALC> gammaBuf_;

    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TQue<QuePosition::VECIN, 1> weightsQueue_;
    TBuf<TPosition::VECCALC> fp32InputBuf_;
    TBuf<TPosition::VECCALC> accumulatorBuf_;
    TBuf<TPosition::VECCALC> productsBuf_;
    TBuf<TPosition::VECCALC> broadcastBuf_;
};

}  // namespace HcPostPreNorm
