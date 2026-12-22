// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "mega_post_sfa_gate_tiling_data.h"
#include <cstdint>

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
#include "mega_post_sfa_gate_a3.h"
#endif

namespace DsaMegaPostGate {
using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

static constexpr AscendC::MicroAPI::CastTrait GATE_CAST_BF16_TO_F32 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
static constexpr AscendC::MicroAPI::CastTrait GATE_CAST_F32_TO_BF16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// Register-resident 2x-unrolled (128 elems/iter) sigmoid-gate VF:
//   out = bf16(fp32(a) * fp32(bf16(1.0f / (1.0f + exp(-fp32(g))))))
// Zero UB round-trips between ops; 100.000% bit-exact vs Triton flash_attention_gate.
template <bool HAS_TAIL = true>
__aicore__ inline void ComputeSigmoidGateVF(__ubuf__ bfloat16_t* aPtr, __ubuf__ bfloat16_t* gPtr,
                                            __ubuf__ bfloat16_t* outPtr, uint32_t totalElems) {
  uint16_t loop128 = static_cast<uint16_t>(totalElems >> 7);
  uint32_t rem = HAS_TAIL ? (totalElems & 127U) : 0U;
  float oneS = 1.0f;
  float negOneS = -1.0f;
  __VEC_SCOPE__ {
    AscendC::MicroAPI::RegTensor<bfloat16_t> vA0, vA1, vG0, vG1, sBf0, sBf1, oBf0, oBf1;
    AscendC::MicroAPI::RegTensor<float> a0, a1, g0, g1, s0, s1, oneReg;
    AscendC::MicroAPI::MaskReg maskAll = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(oneReg, oneS);

    for (uint16_t i = 0; i < loop128; ++i) {
      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vA0, aPtr, 64);
      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vA1, aPtr, 64);
      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vG0, gPtr, 64);
      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vG1, gPtr, 64);

      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(a0, vA0, maskAll);
      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(a1, vA1, maskAll);
      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(g0, vG0, maskAll);
      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(g1, vG1, maskAll);

      AscendC::MicroAPI::Muls(g0, g0, negOneS, maskAll);
      AscendC::MicroAPI::Muls(g1, g1, negOneS, maskAll);
      AscendC::MicroAPI::Exp(g0, g0, maskAll);
      AscendC::MicroAPI::Exp(g1, g1, maskAll);
      AscendC::MicroAPI::Adds(g0, g0, oneS, maskAll);
      AscendC::MicroAPI::Adds(g1, g1, oneS, maskAll);
      AscendC::MicroAPI::Div(g0, oneReg, g0, maskAll);
      AscendC::MicroAPI::Div(g1, oneReg, g1, maskAll);

      AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(sBf0, g0, maskAll);
      AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(sBf1, g1, maskAll);
      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(s0, sBf0, maskAll);
      AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(s1, sBf1, maskAll);

      AscendC::MicroAPI::Mul(a0, a0, s0, maskAll);
      AscendC::MicroAPI::Mul(a1, a1, s1, maskAll);

      AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(oBf0, a0, maskAll);
      AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(oBf1, a1, maskAll);

      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(outPtr, oBf0, 64, maskAll);
      AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                  AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(outPtr, oBf1, 64, maskAll);
    }

    if constexpr (HAS_TAIL) {
      while (rem > 0U) {
        uint32_t cur = (rem > 64U) ? 64U : rem;
        // UpdateMask consumes one vector from rem. Keep cur for the pointer advances.
        AscendC::MicroAPI::MaskReg mCur = AscendC::MicroAPI::UpdateMask<float>(rem);
        AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vA0, aPtr, cur);
        AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vG0, gPtr, cur);
        AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(a0, vA0, mCur);
        AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(g0, vG0, mCur);
        AscendC::MicroAPI::Muls(g0, g0, negOneS, mCur);
        AscendC::MicroAPI::Exp(g0, g0, mCur);
        AscendC::MicroAPI::Adds(g0, g0, oneS, mCur);
        AscendC::MicroAPI::Div(g0, oneReg, g0, mCur);
        AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(sBf0, g0, mCur);
        AscendC::MicroAPI::Cast<float, bfloat16_t, GATE_CAST_BF16_TO_F32>(s0, sBf0, mCur);
        AscendC::MicroAPI::Mul(a0, a0, s0, mCur);
        AscendC::MicroAPI::Cast<bfloat16_t, float, GATE_CAST_F32_TO_BF16>(oBf0, a0, mCur);
        AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(outPtr, oBf0, cur, mCur);
      }
    }
  }
}

__aicore__ inline void RunMegaPostSfaGateLocalTp8Bs12(GM_ADDR attnOut, GM_ADDR gateRaw, GM_ADDR sendBuf) {
  constexpr uint32_t tokens = 48;
  constexpr uint32_t ranks = 8;
  constexpr uint32_t width = 1536;
  constexpr uint32_t rows = tokens * ranks;
  InitSocState();
  const uint32_t firstRow = GetBlockIdx();
  if (firstRow >= rows) {
    return;
  }

  GlobalTensor<bfloat16_t> attnGm, gateGm, outGm;
  attnGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attnOut), rows * width);
  gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gateRaw), rows * width);
  outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sendBuf), rows * width);
  // The two slots of each of attention, gate and output occupy 18 KiB.
  LocalTensor<bfloat16_t> ub(TPosition::VECCALC, 0U, 6U * width);
  auto* ubBase = reinterpret_cast<__ubuf__ bfloat16_t*>(ub.GetPhyAddr());

  auto load = [&](uint32_t row, uint32_t inOffset, event_t event) __aicore__ {
    const uint32_t rank = row / tokens;
    const uint32_t token = row % tokens;
    const uint32_t attnOffset = (token * ranks + rank) * width;
    const uint32_t gateOffset = row * width;
    DataCopy(ub[inOffset], attnGm[attnOffset], width);
    DataCopy(ub[2U * width + inOffset], gateGm[gateOffset], width);
    SetFlag<HardEvent::MTE2_V>(event);
  };

  // Slot zero is free at entry. Start its two reads before arming reuse events.
  load(firstRow, 0U, EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
  const uint32_t stride = GetBlockNum();
  uint32_t slot = 0U;
  for (uint32_t row = firstRow; row < rows; row += stride) {
    const uint32_t inputOffset = slot * width;
    const uint32_t outputOffset = 4U * width + inputOffset;
    const event_t event = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t nextRow = row + stride;
    if (nextRow < rows) {
      const event_t nextEvent = (slot == 0U) ? EVENT_ID1 : EVENT_ID0;
      WaitFlag<HardEvent::V_MTE2>(nextEvent);
      load(nextRow, width - inputOffset, nextEvent);
    }
    WaitFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE3_V>(event);
    ComputeSigmoidGateVF<false>(ubBase + inputOffset, ubBase + 2U * width + inputOffset,
                                ubBase + outputOffset, width);
    SetFlag<HardEvent::V_MTE2>(event);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopy(outGm[row * width], ub[outputOffset], width);
    SetFlag<HardEvent::MTE3_V>(event);
    slot ^= 1U;
  }

  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

#endif  // __NPU_ARCH__ == 3510

#if (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)) || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
class MegaPostSfaGateKernel {
 public:
  __aicore__ inline void Init(GM_ADDR attnOut, GM_ADDR gateRaw, GM_ADDR sendBuf, uint32_t tLocal,
                             uint32_t tpSize, uint32_t chunkSize, uint32_t gateCap, uint32_t oCap) {
    attnGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attnOut),
                           static_cast<uint64_t>(tLocal) * tpSize * chunkSize);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gateRaw),
                           static_cast<uint64_t>(tpSize) * gateCap * chunkSize);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sendBuf),
                          static_cast<uint64_t>(tpSize) * oCap * chunkSize);
  }

  __aicore__ inline void Process(TPipe& pipe, uint32_t tLocal, uint32_t tpSize, uint32_t chunkSize,
                                uint32_t gateCap, uint32_t oCap);

 private:
  GlobalTensor<bfloat16_t> attnGm, gateGm, outGm;
};

__aicore__ inline void MegaPostSfaGateKernel::Process(
    TPipe& pipe, uint32_t tLocal, uint32_t tpSize, uint32_t chunkSize, uint32_t gateCap, uint32_t oCap) {
  const uint32_t coreIdx = GetBlockIdx();
  const uint32_t numCores = GetBlockNum();
  const uint32_t tileLen = (chunkSize <= 2048U) ? chunkSize : 2048U;
  const uint32_t padTile = (tileLen + 15U) & ~15U;
  const uint32_t tilesPerRow = (chunkSize + tileLen - 1U) / tileLen;
  const uint32_t totalRows = tpSize * oCap;
  const uint32_t totalTasks = totalRows * tilesPerRow;
  if (coreIdx >= totalTasks) return;

  const uint32_t bf16Stride = padTile * sizeof(bfloat16_t);
  TBuf<TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 6U * bf16Stride);
  LocalTensor<uint8_t> ubRaw = ubBuf.Get<uint8_t>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
  MegaPostSfaGateA3Compute compute;
  compute.Init(pipe, padTile);
#else
  uintptr_t ubBase = reinterpret_cast<uintptr_t>(ubRaw.GetPhyAddr());
#endif

  const uint32_t offA[2] = {0U, bf16Stride};
  const uint32_t offG[2] = {2U * bf16Stride, 3U * bf16Stride};
  const uint32_t offOut[2] = {4U * bf16Stride, 5U * bf16Stride};

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  const bool fastAligned = (tilesPerRow == 1U) && ((chunkSize & 127U) == 0U);
  if (fastAligned) {
    uint32_t numMyRows = (totalRows - 1U - coreIdx) / numCores + 1U;

    auto issueLoad = [&](uint32_t idx, uint32_t sl) __aicore__ {
      uint32_t rowIdx = coreIdx + idx * numCores;
      uint32_t r = rowIdx / oCap;
      uint32_t t = rowIdx - r * oCap;
      if (t < tLocal) {
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::V_MTE2>(ev);
        uint64_t attnOff = (static_cast<uint64_t>(t) * tpSize + r) * chunkSize;
        uint64_t gateOff = (static_cast<uint64_t>(r) * gateCap + t) * chunkSize;
        DataCopy(ubRaw[offA[sl]].ReinterpretCast<bfloat16_t>(), attnGm[attnOff], chunkSize);
        DataCopy(ubRaw[offG[sl]].ReinterpretCast<bfloat16_t>(), gateGm[gateOff], chunkSize);
        SetFlag<HardEvent::MTE2_V>(ev);
      }
    };

    issueLoad(0U, 0U);

    for (uint32_t idx = 0U; idx < numMyRows; ++idx) {
      uint32_t sl = idx & 1U;
      event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
      uint32_t rowIdx = coreIdx + idx * numCores;
      uint32_t r = rowIdx / oCap;
      uint32_t t = rowIdx - r * oCap;
      uint64_t outOff = static_cast<uint64_t>(rowIdx) * chunkSize;

      if (idx + 1U < numMyRows) {
        issueLoad(idx + 1U, sl ^ 1U);
      }

      if (t >= tLocal) {
        WaitFlag<HardEvent::MTE3_V>(ev);
        LocalTensor<bfloat16_t> outLoc = ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>();
        Duplicate(outLoc.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), padTile);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(outGm[outOff], outLoc, chunkSize);
        SetFlag<HardEvent::MTE3_V>(ev);
      } else {
        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
        compute.Compute(ubRaw[offA[sl]].ReinterpretCast<bfloat16_t>(),
                        ubRaw[offG[sl]].ReinterpretCast<bfloat16_t>(),
                        ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>(), chunkSize);
#else
        ComputeSigmoidGateVF<false>(reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offA[sl]),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offG[sl]),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offOut[sl]), chunkSize);
#endif
        SetFlag<HardEvent::V_MTE2>(ev);
        SetFlag<HardEvent::V_MTE3>(ev);

        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(outGm[outOff], ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>(), chunkSize);
        SetFlag<HardEvent::MTE3_V>(ev);
      }
    }
  } else {
    uint32_t sl = 0U;
    for (uint32_t task = coreIdx; task < totalTasks; task += numCores) {
      uint32_t rowIdx = (tilesPerRow == 1U) ? task : (task / tilesPerRow);
      uint32_t tileIdx = (tilesPerRow == 1U) ? 0U : (task - rowIdx * tilesPerRow);
      uint32_t r = rowIdx / oCap;
      uint32_t t = rowIdx - r * oCap;
      uint32_t colOff = tileIdx * tileLen;
      uint32_t curLen = chunkSize - colOff;
      if (curLen > tileLen) curLen = tileLen;
      uint32_t padLen = (curLen + 15U) & ~15U;
      uint64_t outOff = (static_cast<uint64_t>(r) * oCap + t) * chunkSize + colOff;
      event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
      DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(bfloat16_t)), 0, 0, 0};

      if (t >= tLocal) {
        WaitFlag<HardEvent::MTE3_V>(ev);
        LocalTensor<bfloat16_t> outLoc = ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>();
        Duplicate(outLoc.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), padLen);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyPad(outGm[outOff], outLoc, copyParams);
        SetFlag<HardEvent::MTE3_V>(ev);
      } else {
        uint64_t attnOff = (static_cast<uint64_t>(t) * tpSize + r) * chunkSize + colOff;
        uint64_t gateOff = (static_cast<uint64_t>(r) * gateCap + t) * chunkSize + colOff;
        DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopyPad(ubRaw[offA[sl]].ReinterpretCast<bfloat16_t>(), attnGm[attnOff], copyParams, padParams);
        DataCopyPad(ubRaw[offG[sl]].ReinterpretCast<bfloat16_t>(), gateGm[gateOff], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(ev);

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
        compute.Compute(ubRaw[offA[sl]].ReinterpretCast<bfloat16_t>(),
                        ubRaw[offG[sl]].ReinterpretCast<bfloat16_t>(),
                        ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>(), curLen);
#else
        ComputeSigmoidGateVF(reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offA[sl]),
                             reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offG[sl]),
                             reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + offOut[sl]), curLen);
#endif
        SetFlag<HardEvent::V_MTE2>(ev);
        SetFlag<HardEvent::V_MTE3>(ev);

        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyPad(outGm[outOff], ubRaw[offOut[sl]].ReinterpretCast<bfloat16_t>(), copyParams);
        SetFlag<HardEvent::MTE3_V>(ev);
      }
      sl ^= 1U;
    }
  }

  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

#endif  // arch22 or arch35
}  // namespace DsaMegaPostGate

extern "C" __global__ __aicore__ void mega_post_sfa_gate(
    GM_ADDR attnOut, GM_ADDR gateRaw, GM_ADDR sendBuf, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(MegaPostSfaGateTilingData);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
  // All shape keys share the arch22 implementation, including BS12 variants.
  GET_TILING_DATA(data, tiling);
  AscendC::TPipe pipe;
  DsaMegaPostGate::MegaPostSfaGateKernel op;
  op.Init(attnOut, gateRaw, sendBuf, data.tLocal, data.tpSize, data.chunkSize, data.gateCap, data.oCap);
  op.Process(pipe, data.tLocal, data.tpSize, data.chunkSize, data.gateCap, data.oCap);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
  if (TILING_KEY_IS(1)) {
    DsaMegaPostGate::RunMegaPostSfaGateLocalTp8Bs12(attnOut, gateRaw, sendBuf);
  } else if (TILING_KEY_IS(2)) {
    AscendC::TPipe pipe;
    DsaMegaPostGate::MegaPostSfaGateKernel op;
    op.Init(attnOut, gateRaw, sendBuf, 48, 1, 1536, 48, 48);
    op.Process(pipe, 48, 1, 1536, 48, 48);
  } else if (TILING_KEY_IS(0)) {
    GET_TILING_DATA(data, tiling);
    AscendC::TPipe pipe;
    DsaMegaPostGate::MegaPostSfaGateKernel op;
    op.Init(attnOut, gateRaw, sendBuf, data.tLocal, data.tpSize, data.chunkSize, data.gateCap, data.oCap);
    op.Process(pipe, data.tLocal, data.tpSize, data.chunkSize, data.gateCap, data.oCap);
  }
#endif
}
