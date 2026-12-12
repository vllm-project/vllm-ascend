// SPDX-License-Identifier: Apache-2.0
#include "fused_transpose_gated_rmsnorm_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
#include "fused_transpose_gated_rmsnorm_a3.h"
#endif

using namespace AscendC;

namespace {

constexpr int32_t HEAD_DIM = 128;
constexpr uint32_t UB_BYTES_NORM = 96u * 1024u;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using namespace AscendC::MicroAPI;

constexpr CastTrait NORM_CAST_B16_TO_B32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};
constexpr CastTrait NORM_CAST_B32_TO_B16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

template <bool kIsSilu, bool kWeightFp32>
__aicore__ inline void ComputeGatedRmsNorm128Regbase(__ubuf__ bfloat16_t* xAddr, __ubuf__ bfloat16_t* gAddr,
                                                     __ubuf__ uint8_t* wRawAddr, __ubuf__ bfloat16_t* yAddr,
                                                     int32_t numHeadsRows, float eps) {
  __VEC_SCOPE__ {
    MaskReg mask;
    uint32_t full64 = 64u;
    mask = UpdateMask<float>(full64);

    RegTensor<bfloat16_t> raw0, raw1;
    RegTensor<float> w0, w1, oneReg;
    Duplicate<float>(oneReg, 1.0f, mask);

    // Load weight[0..127] ONCE into w0, w1!
    if constexpr (kWeightFp32) {
      __ubuf__ float* wF = reinterpret_cast<__ubuf__ float*>(wRawAddr);
      LoadAlign<float>(w0, wF);
      LoadAlign<float>(w1, wF + 64);
    } else {
      __ubuf__ bfloat16_t* wB = reinterpret_cast<__ubuf__ bfloat16_t*>(wRawAddr);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, wB);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, wB + 64);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(w0, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(w1, raw1, mask);
    }

    RegTensor<float> x0, x1, g0, g1, sq, sumReg, rstdReg, tmp0, tmp1;
    RegTensor<float> x2, x3, g2, g3, sqB, sumRegB, rstdRegB, tmp2, tmp3;

    constexpr float kInvDim = 1.0f / 128.0f;

    // 2-head interleaved RegBase SIMD loop (hides Reduce/Sqrt/Exp/Div latency!)
    const uint16_t numPairs = static_cast<uint16_t>(numHeadsRows >> 1);
    for (uint16_t p = 0; p < numPairs; ++p) {
      const uint32_t offA = static_cast<uint32_t>(p) * 256u;
      const uint32_t offB = offA + 128u;

      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, xAddr + offA);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, xAddr + offA + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x0, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x1, raw1, mask);

      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, xAddr + offB);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, xAddr + offB + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x2, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x3, raw1, mask);

      Mul(sq, x0, x0, mask);
      Mul(sqB, x2, x2, mask);
      MulAddDst(sq, x1, x1, mask);
      MulAddDst(sqB, x3, x3, mask);

      Reduce<ReduceType::SUM>(sumReg, sq, mask);
      Reduce<ReduceType::SUM>(sumRegB, sqB, mask);

      Muls(sumReg, sumReg, kInvDim, mask);
      Muls(sumRegB, sumRegB, kInvDim, mask);
      Adds(sumReg, sumReg, eps, mask);
      Adds(sumRegB, sumRegB, eps, mask);
      Sqrt(sumReg, sumReg, mask);
      Sqrt(sumRegB, sumRegB, mask);
      Div(sumReg, oneReg, sumReg, mask);
      Div(sumRegB, oneReg, sumRegB, mask);
      Duplicate<float, HighLowPart::LOWEST>(rstdReg, sumReg, mask);
      Duplicate<float, HighLowPart::LOWEST>(rstdRegB, sumRegB, mask);

      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, gAddr + offA);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, gAddr + offA + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g0, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g1, raw1, mask);

      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, gAddr + offB);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, gAddr + offB + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g2, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g3, raw1, mask);

      Mul(x0, x0, rstdReg, mask);
      Mul(x1, x1, rstdReg, mask);
      Mul(x2, x2, rstdRegB, mask);
      Mul(x3, x3, rstdRegB, mask);

      Mul(x0, x0, w0, mask);
      Mul(x1, x1, w1, mask);
      Mul(x2, x2, w0, mask);
      Mul(x3, x3, w1, mask);

      Neg(tmp0, g0, mask);
      Neg(tmp1, g1, mask);
      Neg(tmp2, g2, mask);
      Neg(tmp3, g3, mask);
      Exp(tmp0, tmp0, mask);
      Exp(tmp1, tmp1, mask);
      Exp(tmp2, tmp2, mask);
      Exp(tmp3, tmp3, mask);
      Adds(tmp0, tmp0, 1.0f, mask);
      Adds(tmp1, tmp1, 1.0f, mask);
      Adds(tmp2, tmp2, 1.0f, mask);
      Adds(tmp3, tmp3, 1.0f, mask);

      if constexpr (kIsSilu) {
        Div(g0, g0, tmp0, mask);
        Div(g1, g1, tmp1, mask);
        Div(g2, g2, tmp2, mask);
        Div(g3, g3, tmp3, mask);
      } else {
        Div(g0, oneReg, tmp0, mask);
        Div(g1, oneReg, tmp1, mask);
        Div(g2, oneReg, tmp2, mask);
        Div(g3, oneReg, tmp3, mask);
      }

      Mul(x0, x0, g0, mask);
      Mul(x1, x1, g1, mask);
      Mul(x2, x2, g2, mask);
      Mul(x3, x3, g3, mask);

      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw0, x0, mask);
      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw1, x1, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offA, raw0, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offA + 64u, raw1, mask);

      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw0, x2, mask);
      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw1, x3, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offB, raw0, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offB + 64u, raw1, mask);
    }

    if ((numHeadsRows & 1) != 0) {
      const uint32_t offA = static_cast<uint32_t>(numHeadsRows - 1) * 128u;
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, xAddr + offA);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, xAddr + offA + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x0, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(x1, raw1, mask);

      Mul(sq, x0, x0, mask);
      MulAddDst(sq, x1, x1, mask);
      Reduce<ReduceType::SUM>(sumReg, sq, mask);
      Muls(sumReg, sumReg, kInvDim, mask);
      Adds(sumReg, sumReg, eps, mask);
      Sqrt(sumReg, sumReg, mask);
      Div(sumReg, oneReg, sumReg, mask);
      Duplicate<float, HighLowPart::LOWEST>(rstdReg, sumReg, mask);

      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, gAddr + offA);
      LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, gAddr + offA + 64u);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g0, raw0, mask);
      Cast<float, bfloat16_t, NORM_CAST_B16_TO_B32>(g1, raw1, mask);

      Mul(x0, x0, rstdReg, mask);
      Mul(x1, x1, rstdReg, mask);
      Mul(x0, x0, w0, mask);
      Mul(x1, x1, w1, mask);

      Neg(tmp0, g0, mask);
      Neg(tmp1, g1, mask);
      Exp(tmp0, tmp0, mask);
      Exp(tmp1, tmp1, mask);
      Adds(tmp0, tmp0, 1.0f, mask);
      Adds(tmp1, tmp1, 1.0f, mask);
      if constexpr (kIsSilu) {
        Div(g0, g0, tmp0, mask);
        Div(g1, g1, tmp1, mask);
      } else {
        Div(g0, oneReg, tmp0, mask);
        Div(g1, oneReg, tmp1, mask);
      }
      Mul(x0, x0, g0, mask);
      Mul(x1, x1, g1, mask);

      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw0, x0, mask);
      Cast<bfloat16_t, float, NORM_CAST_B32_TO_B16>(raw1, x1, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offA, raw0, mask);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yAddr + offA + 64u, raw1, mask);
    }
  }
}
#endif

}  // namespace

// =========================================================================
// W1-c: FusedTransposeGatedRmsNorm (replaces Transpose(7.45) + layer_norm_gated(5.65) + Transpose(6.03) = 19.13us!)
// Inputs:
//   x            : [num_actual_tokens, tp_size * rank_heads, 128] BF16 (contiguous)
//   received_gate: [tp_size, capacity, rank_heads, 128] BF16 (contiguous, directly from all_to_all!)
//   weight       : [128] FP32 or BF16
// Output:
//   send_buf     : [tp_size, capacity, rank_heads, 128] BF16 (contiguous, directly ready for o_proj all_to_all!)
// Safety:
//   Explicitly writes exact 0.0 for all padded tokens `tok >= num_actual_tokens` (ACLGraph poisoned-NaN buffer safe!).
// Sharding:
//   AIVs partition the work by rank and token chunk:
//     T=8 (cap=32): 8 ranks * 8 chunks = 64 blocks, 4 tokens/core (48 heads = 12KB contiguous gate/out!)
//     T=4 (cap=16): 8 ranks * 8 chunks = 64 blocks, 2 tokens/core (24 heads = 6KB contiguous gate/out!)
// =========================================================================
class FusedTransposeGatedRmsnormKernel {
 public:
  template <bool kWeightFp32>
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR receivedGate, GM_ADDR weight, GM_ADDR sendBuf) {
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(receivedGate));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sendBuf));
    if constexpr (kWeightFp32) {
      wGmF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight));
    } else {
      wGmB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    }
  }

  template <bool kIsSilu, bool kWeightFp32>
  __aicore__ inline void Process(TPipe& pipe, int32_t tpSize, int32_t capacity, int32_t numActualTokens,
                                int32_t rankHeads, int32_t chunksPerRank, int32_t tokPerChunk, float eps,
                                int32_t gateStride);
  template <bool kWeightFp32>
  __aicore__ inline void ProcessBs12(TPipe& pipe, float eps);

 private:
  GlobalTensor<bfloat16_t> xGm, gGm, yGm, wGmB;
  GlobalTensor<float> wGmF;
};

template <bool kIsSilu, bool kWeightFp32>
__aicore__ inline void FusedTransposeGatedRmsnormKernel::Process(
    TPipe& pipe, int32_t tpSize, int32_t capacity, int32_t numActualTokens, int32_t rankHeads,
    int32_t chunksPerRank, int32_t tokPerChunk, float eps, int32_t gateStride) {
  const uint32_t blockIdx = GetBlockIdx();
  const uint32_t blockNum = GetBlockNum();
  const uint32_t totalTasks = static_cast<uint32_t>(tpSize) * static_cast<uint32_t>(chunksPerRank);
  const int32_t chunkWidth = rankHeads * HEAD_DIM;  // 12 * 128 = 1536
  const int32_t fullWidth = tpSize * chunkWidth;    // 8 * 1536 = 12288

  TBuf<TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, UB_BYTES_NORM);
  LocalTensor<bfloat16_t> ubAll = ubBuf.Get<bfloat16_t>();

  // UB layout:
  //   [0 .. 255] (512B): weight (128 * 4B = 512B for fp32, or 256B for bf16)
  //   [256 .. ]: xUb (max 8 tokens * 1536 = 12288 bf16 = 24KB)
  //   [256 + 12288 .. ]: gUb (24KB)
  //   [256 + 24576 .. ]: yUb (24KB)
  constexpr int32_t kWeightElemsB16 = 256;  // 512 bytes (256B aligned)
  constexpr int32_t kMaxChunkTok = 8;
  const int32_t maxElems = kMaxChunkTok * chunkWidth;
  LocalTensor<bfloat16_t> xUb = ubAll[kWeightElemsB16];
  LocalTensor<bfloat16_t> gUb = ubAll[kWeightElemsB16 + maxElems];
  LocalTensor<bfloat16_t> yUb = ubAll[kWeightElemsB16 + 2 * maxElems];

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
  TBuf<TPosition::VECCALC> scratchBuf;
  pipe.InitBuffer(scratchBuf, 6 * HEAD_DIM * sizeof(float));
  auto scratch = scratchBuf.Get<float>();
#endif

  // Load weight[128] ONCE into UB[0]
  if constexpr (kWeightFp32) {
    LocalTensor<float> wUbF = ubBuf.Get<float>();
    DataCopy(wUbF, wGmF, HEAD_DIM);
  } else {
    DataCopy(ubAll, wGmB, HEAD_DIM);
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

  const uint16_t blkLen = static_cast<uint16_t>(chunkWidth >> 4);                 // 1536 / 16 = 96
  const uint16_t xGapBlk = static_cast<uint16_t>((fullWidth - chunkWidth) >> 4);  // (12288 - 1536) / 16 = 672

  for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
    const int32_t rank = static_cast<int32_t>(task / static_cast<uint32_t>(chunksPerRank));
    const int32_t chunkIdx =
        static_cast<int32_t>(task - static_cast<uint32_t>(rank) * static_cast<uint32_t>(chunksPerRank));
    const int32_t tokStart = chunkIdx * tokPerChunk;
    if (tokStart >= capacity) {
      continue;
    }
    const int32_t totalTok = (tokPerChunk <= capacity - tokStart) ? tokPerChunk : (capacity - tokStart);

    // Process in sub-chunks of <= kMaxChunkTok tokens
    for (int64_t tOff = 0; tOff < totalTok; tOff += kMaxChunkTok) {
      const int32_t t0 = tokStart + tOff;
      const int32_t nTok = (kMaxChunkTok <= totalTok - tOff) ? kMaxChunkTok : static_cast<int32_t>(totalTok - tOff);
      const int32_t validTok =
          (t0 >= numActualTokens) ? 0 : ((t0 + nTok <= numActualTokens) ? nTok : (numActualTokens - t0));
      const int32_t padTok = nTok - validTok;
      const int64_t gOutBase = (static_cast<int64_t>(rank) * capacity + t0) * chunkWidth;

      if (validTok > 0) {
        // 1. Load x[t0..t0+validTok-1, rank*chunkWidth : +chunkWidth] via ONE 2D DataCopy!
        const int64_t xBase = static_cast<int64_t>(t0) * fullWidth + static_cast<int64_t>(rank) * chunkWidth;
        if (validTok > 1) {
          const DataCopyParams xParams{static_cast<uint16_t>(validTok), blkLen, xGapBlk, 0};
          DataCopy(xUb, xGm[xBase], xParams);
        } else {
          DataCopy(xUb, xGm[xBase], chunkWidth);
        }
        // 2. Load received_gate[rank, t0..t0+validTok-1, :] via ONE contiguous DataCopy!
        if (gateStride != chunkWidth) {
          const DataCopyExtParams gateParams{
              static_cast<uint16_t>(validTok), static_cast<uint32_t>(chunkWidth * sizeof(bfloat16_t)),
              static_cast<uint32_t>((gateStride - chunkWidth) * sizeof(bfloat16_t)), 0, 0};
          const DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, static_cast<bfloat16_t>(0)};
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
          DataCopyPad(gUb, gGm[static_cast<int64_t>(t0) * gateStride], gateParams, noPad);
#else
          DataCopyPad<bfloat16_t, PaddingMode::Normal>(gUb, gGm[static_cast<int64_t>(t0) * gateStride], gateParams,
                                                       noPad);
#endif
        } else {
          DataCopy(gUb, gGm[gOutBase], validTok * chunkWidth);
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        ComputeGatedRmsNorm128Regbase<kIsSilu, kWeightFp32>(
            (__ubuf__ bfloat16_t*)xUb.GetPhyAddr(), (__ubuf__ bfloat16_t*)gUb.GetPhyAddr(),
            (__ubuf__ uint8_t*)ubAll.GetPhyAddr(), (__ubuf__ bfloat16_t*)yUb.GetPhyAddr(), validTok * rankHeads, eps);
#elif defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
        ComputeGatedRmsNorm128A3<kIsSilu, kWeightFp32>(
            xUb, gUb, ubAll, yUb, scratch, validTok * rankHeads, eps);
#endif
      }

      if (padTok > 0) {
        // Explicitly zero padded output tokens (ACLGraph poisoned-NaN buffer safety!)
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
        Duplicate(yUb[validTok * chunkWidth].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0),
                  padTok * chunkWidth);
#else
        Duplicate(yUb[validTok * chunkWidth], static_cast<bfloat16_t>(0.0f), padTok * chunkWidth);
#endif
      }

      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

      // 3. Write send_buf[rank, t0..t0+nTok-1, :] via ONE contiguous DataCopy!
      DataCopy(yGm[gOutBase], yUb, nTok * chunkWidth);
      if (kMaxChunkTok < totalTok - tOff || task + blockNum < totalTasks) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      }
    }
  }
}

// The full BS12 production layout assigns six adjacent tokens of one rank to each AIV.
template <bool kWeightFp32>
__aicore__ inline void FusedTransposeGatedRmsnormKernel::ProcessBs12(TPipe& pipe, float eps) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
  constexpr int32_t kRanks = 8;
  constexpr int32_t kCapacity = 48;
  constexpr int32_t kHeads = 12;
  constexpr int32_t kRows = 6;
  constexpr int32_t kWidth = kHeads * HEAD_DIM;
  constexpr int32_t kTile = kRows * kWidth;
  constexpr int32_t kWeightSpace = 256;
  const uint32_t worker = GetBlockIdx();
  const uint32_t rank = worker >> 3U;
  const uint32_t token = (worker & 7U) * kRows;
  const uint32_t xOffset = (token * kRanks + rank) * kWidth;
  const uint32_t gateOffset = (rank * kCapacity + token) * kWidth;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, (kWeightSpace + kTile * 3U) * sizeof(bfloat16_t));
  auto ub = buffer.Get<bfloat16_t>();
  auto xUb = ub[kWeightSpace];
  auto gUb = ub[kWeightSpace + kTile];
  auto yUb = ub[kWeightSpace + kTile * 2U];
  constexpr uint16_t kRowBlocks = kWidth * sizeof(bfloat16_t) / 32U;
  const DataCopyParams xParams{kRows, kRowBlocks, (kRanks - 1U) * kRowBlocks, 0};
  if constexpr (kWeightFp32) {
    DataCopy(buffer.Get<float>(), wGmF, HEAD_DIM);
  } else {
    DataCopy(ub, wGmB, HEAD_DIM);
  }
  DataCopy(xUb, xGm[xOffset], xParams);
  DataCopy(gUb, gGm[gateOffset], kTile);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  ComputeGatedRmsNorm128Regbase<false, kWeightFp32>(
      reinterpret_cast<__ubuf__ bfloat16_t*>(xUb.GetPhyAddr()),
      reinterpret_cast<__ubuf__ bfloat16_t*>(gUb.GetPhyAddr()), reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr()),
      reinterpret_cast<__ubuf__ bfloat16_t*>(yUb.GetPhyAddr()), kRows * kHeads, eps);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  DataCopy(yGm[gateOffset], yUb, kTile);
#endif
}

extern "C" __global__ __aicore__ void fused_transpose_gated_rmsnorm(
    GM_ADDR x, GM_ADDR gate, GM_ADDR weight, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(FusedTransposeGatedRmsnormTilingData);
  TPipe pipe;
  FusedTransposeGatedRmsnormKernel op;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
  // The default epsilon key needs no device read of the tiling data.
  if (TILING_KEY_IS(6)) {
    op.Init<false>(x, gate, weight, output);
    op.ProcessBs12<false>(pipe, 1.0e-6f);
    return;
  }
#endif
  GET_TILING_DATA(data, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
  if (TILING_KEY_IS(4)) {
    op.Init<true>(x, gate, weight, output);
    op.ProcessBs12<true>(pipe, data.eps);
    return;
  }
  if (TILING_KEY_IS(5)) {
    op.Init<false>(x, gate, weight, output);
    op.ProcessBs12<false>(pipe, data.eps);
    return;
  }
#endif
  if (TILING_KEY_IS(0)) {
    op.Init<false>(x, gate, weight, output);
    op.Process<false, false>(pipe, data.tpSize, data.capacity,
        data.tokens, data.rankHeads, data.chunksPerRank, data.tokensPerChunk, data.eps, data.gateStride);
  } else if (TILING_KEY_IS(1)) {
    op.Init<true>(x, gate, weight, output);
    op.Process<false, true>(pipe, data.tpSize, data.capacity,
        data.tokens, data.rankHeads, data.chunksPerRank, data.tokensPerChunk, data.eps, data.gateStride);
  } else if (TILING_KEY_IS(2)) {
    op.Init<false>(x, gate, weight, output);
    op.Process<true, false>(pipe, data.tpSize, data.capacity,
        data.tokens, data.rankHeads, data.chunksPerRank, data.tokensPerChunk, data.eps, data.gateStride);
  } else if (TILING_KEY_IS(3)) {
    op.Init<true>(x, gate, weight, output);
    op.Process<true, true>(pipe, data.tpSize, data.capacity,
        data.tokens, data.rankHeads, data.chunksPerRank, data.tokensPerChunk, data.eps, data.gateStride);
  }
}
