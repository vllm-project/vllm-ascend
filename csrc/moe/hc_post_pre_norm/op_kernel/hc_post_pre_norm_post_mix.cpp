/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <cstdint>

#include "hc_post_pre_norm_config.h"
#include "kernel_operator.h"

#if __has_include("../../hc_pre/op_kernel/hc_pre_base.h")
  #include "../../hc_pre/op_kernel/hc_pre_base.h"
#else
  #include "../hc_pre/hc_pre_base.h"
#endif

namespace HcPostPreNorm {

using namespace AscendC;

class KernelPostMix {
 public:
  __aicore__ inline void Init(GM_ADDR attnOut, GM_ADDR residual, GM_ADDR attnPost, GM_ADDR attnComb, GM_ADDR attnPre,
                              GM_ADDR newResidual, GM_ADDR mixedInput, uint32_t numRows, uint32_t hidden,
                              uint32_t vectorCores, TPipe* pipe) {
    hidden_ = hidden;
    vectorCores_ = vectorCores;
    totalTiles_ = static_cast<uint64_t>(numRows) * kTilesPerRow;

    const uint64_t activationElements = static_cast<uint64_t>(numRows) * hidden;
    const uint64_t residualElements = activationElements * kRoutes;
    const uint64_t mixElements = static_cast<uint64_t>(numRows) * kRoutes;

    attnOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attnOut), activationElements);
    residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual), residualElements);
    attnPostGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attnPost), mixElements);
    attnCombGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attnComb), mixElements * kRoutes);
    attnPreGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attnPre), mixElements);
    newResidualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(newResidual), residualElements);
    mixedInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixedInput), activationElements);

    pipe->InitBuffer(bf16InputBuf_, (kRoutes + 1) * kTileElements * sizeof(bfloat16_t));
    pipe->InitBuffer(bf16OutputBuf_, (kRoutes + 1) * kTileElements * sizeof(bfloat16_t));
    pipe->InitBuffer(fp32InputBuf_, (kRoutes + 1) * kTileElements * sizeof(float));
    pipe->InitBuffer(accumulatorBuf_, kRoutes * kTileElements * sizeof(float));
    pipe->InitBuffer(productsBuf_, kRoutes * kTileElements * sizeof(float) + kBankOffset);
    pipe->InitBuffer(weightsBuf_, (kRoutes + 2) * HcPre::BLOCK_SIZE);
    pipe->InitBuffer(broadcastBuf_, (kRoutes + 2) * HcPre::REPEAT_SIZE);
  }

  __aicore__ inline void Process() {
    // Give each AIV consecutive tiles so all tiles of a row can reuse the same weights.
    const uint64_t block = GetBlockIdx();
    const uint64_t perCore = (totalTiles_ + vectorCores_ - 1) / vectorCores_;
    const uint64_t first = block * perCore;
    const uint64_t end = first + perCore < totalTiles_ ? first + perCore : totalTiles_;
    for (uint64_t tile = first; tile < end; ++tile) {
      const uint64_t token = tile / kTilesPerRow;
      const uint32_t col = static_cast<uint32_t>(tile % kTilesPerRow) * kTileElements;
      if (tile == first || col == 0) {
        LoadWeights(token);
      }
      ProcessTile(token, col);
    }
  }

 private:
  static constexpr uint32_t kRoutes = kHcMult;
  static constexpr uint32_t kTileElements = 1024;
  static constexpr uint32_t kTilesPerRow = kHiddenSize / kTileElements;
  static constexpr uint32_t kFp32BlockElements = HcPre::BLOCK_SIZE / sizeof(float);
  static constexpr uint32_t kRepeatElements = HcPre::REPEAT_SIZE / sizeof(float);
  static constexpr uint32_t kBankOffset = 256;
  static_assert(kHiddenSize % kTileElements == 0 && kTileElements % kRepeatElements == 0);

  template <HardEvent event>
  __aicore__ inline void WaitForPipe() {
    const auto eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
  }

  __aicore__ inline void LoadWeights(uint64_t token) {
    const uint64_t offset = token * kRoutes;
    auto weights = weightsBuf_.Get<float>();
    auto broadcast = broadcastBuf_.Get<float>();
    // CopyIn pads each four-element row to one UB block for Brcb.
    HcPre::CopyIn(attnPreGm_[offset], weights, 1, kRoutes);
    HcPre::CopyIn(attnPostGm_[offset], weights[kFp32BlockElements], 1, kRoutes);
    HcPre::CopyIn(attnCombGm_[offset * kRoutes], weights[2 * kFp32BlockElements], kRoutes, kRoutes);
    WaitForPipe<HardEvent::MTE2_V>();
    for (uint32_t i = 0; i < kRoutes + 2; ++i) {
      Brcb(broadcast[i * kRepeatElements], weights[i * kFp32BlockElements], 1,
           {HcPre::DEFAULT_BLOCK_STRIDE, HcPre::DEFAULT_REPEAT_STRIDE});
    }
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void BroadcastMul(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> weights) {
    const BinaryRepeatParams params = {1, 1, 0, HcPre::DEFAULT_REPEAT_STRIDE, HcPre::DEFAULT_REPEAT_STRIDE, 0};
    for (uint32_t route = 0; route < kRoutes; ++route) {
      Mul(dst[route * kTileElements], src, weights[route * kFp32BlockElements], kRepeatElements,
          kTileElements / kRepeatElements, params);
    }
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void ProcessTile(uint64_t token, uint32_t col) {
    constexpr uint32_t count = kTileElements;
    const uint64_t activationOffset = token * hidden_ + col;
    const uint64_t residualOffset = token * kRoutes * hidden_ + col;
    const uint32_t rowGap = hidden_ - count;

    auto bf16Input = bf16InputBuf_.Get<bfloat16_t>();
    auto updated = bf16OutputBuf_.Get<bfloat16_t>();
    auto mixed = updated[kRoutes * count];
    auto fp32Input = fp32InputBuf_.Get<float>();
    auto accumulator = accumulatorBuf_.Get<float>();
    auto products = productsBuf_.Get<float>()[kBankOffset / sizeof(float)];
    auto broadcast = broadcastBuf_.Get<float>();

    HcPre::CopyIn(attnOutGm_[activationOffset], bf16Input, 1, count);
    HcPre::CopyIn(residualGm_[residualOffset], bf16Input[count], kRoutes, count, rowGap);
    WaitForPipe<HardEvent::MTE2_V>();
    Cast(fp32Input, bf16Input, RoundMode::CAST_NONE, (kRoutes + 1) * count);
    PipeBarrier<PIPE_V>();

    BroadcastMul(accumulator, fp32Input, broadcast[kRepeatElements]);
    // comb is indexed by [input route, output route].
    for (uint32_t src = 0; src < kRoutes; ++src) {
      BroadcastMul(products, fp32Input[(src + 1) * count], broadcast[(src + 2) * kRepeatElements]);
      Add(accumulator, accumulator, products, kRoutes * count);
      PipeBarrier<PIPE_V>();
    }

    // Pre consumes the same BF16 residual that is written to GM.
    Cast(updated, accumulator, RoundMode::CAST_RINT, kRoutes * count);
    PipeBarrier<PIPE_V>();
    HcPre::ProcessYHc4(mixed, updated, weightsBuf_.Get<float>(), broadcast, fp32Input, accumulator, 1, count,
                       /*needBrc=*/false);

    WaitForPipe<HardEvent::V_MTE3>();
    HcPre::CopyOut(updated, newResidualGm_[residualOffset], kRoutes, count, rowGap);
    HcPre::CopyOut(mixed, mixedInputGm_[activationOffset], 1, count);
    WaitForPipe<HardEvent::MTE3_MTE2>();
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

  TBuf<TPosition::VECCALC> bf16InputBuf_;
  TBuf<TPosition::VECCALC> bf16OutputBuf_;
  TBuf<TPosition::VECCALC> fp32InputBuf_;
  TBuf<TPosition::VECCALC> accumulatorBuf_;
  TBuf<TPosition::VECCALC> productsBuf_;
  TBuf<TPosition::VECCALC> weightsBuf_;
  TBuf<TPosition::VECCALC> broadcastBuf_;
};

}  // namespace HcPostPreNorm
