/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CHUNK_GATED_DELTA_RULE_COMPUTE_WY_ARCH20_CUBE_H
#define CHUNK_GATED_DELTA_RULE_COMPUTE_WY_ARCH20_CUBE_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace ChunkGatedDeltaRuleComputeWy {

using namespace AscendC;

// Atlas 310P / inference AI Core: half x half -> float via Cube.
using WyMmCType = MatmulType<TPosition::VECCALC, CubeFormat::ND, float>;
using WyMmBiasType = MatmulType<TPosition::VECCALC, CubeFormat::ND, float>;

using WyMmAUbType = MatmulType<TPosition::VECCALC, CubeFormat::ND, half, false>;
using WyMmBUbTransType = MatmulType<TPosition::VECCALC, CubeFormat::ND, half, true>;
using WyMatmulBTransUb = matmul::MatmulImpl<WyMmAUbType, WyMmBUbTransType, WyMmCType, WyMmBiasType>;
// (half-C UB output wedges the 310P cube — aicore timeout; keep C fp32)

constexpr uint32_t WY_CUBE_CHUNK = 64;
// Preserve the existing per-core GM workspace layout and snapshot offset.
constexpr uint32_t WY_CUBE_MAX_HEAD = 128;
constexpr uint32_t WY_CUBE_STAGING_A_BYTES = WY_CUBE_CHUNK * WY_CUBE_MAX_HEAD * sizeof(half);
constexpr uint32_t WY_CUBE_STAGING_B_BYTES = WY_CUBE_CHUNK * WY_CUBE_MAX_HEAD * sizeof(half);
constexpr uint32_t WY_CUBE_SNAP_OFF = WY_CUBE_STAGING_A_BYTES + WY_CUBE_STAGING_B_BYTES;

class WyCubeGemm {
 public:
  __aicore__ inline void Init(const TCubeTiling *attnTiling, TPipe *pipe, LocalTensor<uint8_t> localWs)
  {
    mmAttn_.SetSubBlockIdx(0);
    mmAttn_.Init(attnTiling, pipe);
    // Keep Init at 64^3. GemmATransB resets the shape for partial K slices.
    mmAttn_.SetOrgShape(WY_CUBE_CHUNK, WY_CUBE_CHUNK, WY_CUBE_CHUNK);
    mmAttn_.SetSingleShape(WY_CUBE_CHUNK, WY_CUBE_CHUNK, WY_CUBE_CHUNK);
    mmAttn_.SetLocalWorkspace(localWs);
  }

  // C[64,64] = A[64,K] @ B[64,K]^T
  // K is split into <=64 slices and accumulated in UB: on 310P a gram matmul whose inner
  // K exceeds 64 (i.e. needs more than one K iteration) hangs the AI core (aicore timeout).
  __aicore__ inline void GemmATransB(LocalTensor<float> cUb, const LocalTensor<half> aUb, const LocalTensor<half> bUb,
                                     LocalTensor<float> accScratch, LocalTensor<half> halfScratch, uint32_t kDim,
                                     uint32_t aLda, uint32_t bLda)
  {
    // Each K slice is restaged contiguously so no cube call — including its
    // OrgShape strides — ever sees a dimension above 64 (128 hangs the aicore).
    for (uint32_t k0 = 0; k0 < kDim; k0 += WY_CUBE_CHUNK) {
      const uint32_t kCur = (kDim - k0) < WY_CUBE_CHUNK ? (kDim - k0) : WY_CUBE_CHUNK;
      // UB-fed: K slices are compact-copied inside UB (halfScratch) instead of
      // round-tripping through the GM staging buffers.
      LocalTensor<half> aFeed = aUb;
      LocalTensor<half> bFeed = bUb;
      if (!(k0 == 0 && aLda == kCur)) {
        Muls(halfScratch, aUb[k0], static_cast<half>(1), static_cast<uint64_t>(kCur), WY_CUBE_CHUNK,
             {1, 1, static_cast<uint8_t>(kCur * sizeof(half) / 32), static_cast<uint8_t>(aLda * sizeof(half) / 32)});
        aFeed = halfScratch;
      }
      if (!(k0 == 0 && bLda == kCur)) {
        Muls(halfScratch[WY_CUBE_CHUNK * WY_CUBE_CHUNK], bUb[k0], static_cast<half>(1), static_cast<uint64_t>(kCur),
             WY_CUBE_CHUNK,
             {1, 1, static_cast<uint8_t>(kCur * sizeof(half) / 32), static_cast<uint8_t>(bLda * sizeof(half) / 32)});
        bFeed = halfScratch[WY_CUBE_CHUNK * WY_CUBE_CHUNK];
      }
      PipeBarrier<PIPE_V>();
      WaitVToMte3();
      if (kCur != WY_CUBE_CHUNK) {
        mmAttn_.SetOrgShape(WY_CUBE_CHUNK, WY_CUBE_CHUNK, static_cast<int>(kCur));
        mmAttn_.SetSingleShape(WY_CUBE_CHUNK, WY_CUBE_CHUNK, static_cast<int>(kCur));
      }
      mmAttn_.SetTensorA(aFeed, false);
      mmAttn_.SetTensorB(bFeed, true);
      if (k0 == 0) {
        mmAttn_.IterateAll(cUb);
      } else {
        mmAttn_.IterateAll(accScratch);
      }
      PipeBarrier<PIPE_ALL>();
      if (k0 != 0) {
        Add(cUb, cUb, accScratch, WY_CUBE_CHUNK * WY_CUBE_CHUNK);
        PipeBarrier<PIPE_V>();
      }
    }
  }

 private:
  __aicore__ inline void WaitVToMte3() const
  {
    event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(evt);
    WaitFlag<HardEvent::V_MTE3>(evt);
  }

  WyMatmulBTransUb mmAttn_;
};

}  // namespace ChunkGatedDeltaRuleComputeWy

#endif  // CHUNK_GATED_DELTA_RULE_COMPUTE_WY_ARCH20_CUBE_H
