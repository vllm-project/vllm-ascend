// SPDX-License-Identifier: Apache-2.0
#include "fast_concat_qkv_beta_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t kRowsPerBatch = 8;
constexpr int32_t kUbAlignElements = 16;
constexpr uint32_t kUbBytes = 128U * 1024U;

class FastConcatQkvBeta {
 public:
  __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR beta, GM_ADDR packed) {
    qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(beta));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
  }

  __aicore__ inline void Process(
      TPipe& pipe, int32_t numRows, int32_t qkvWidth, int32_t betaWidth, int32_t betaRowStride);

 private:
  GlobalTensor<bfloat16_t> qkvGm_;
  GlobalTensor<bfloat16_t> betaGm_;
  GlobalTensor<bfloat16_t> outGm_;
};

__aicore__ inline void FastConcatQkvBeta::Process(
    TPipe& pipe, int32_t numRows, int32_t qkvWidth, int32_t betaWidth, int32_t betaRowStride) {
  const uint32_t blockIdx = GetBlockIdx();
  const uint32_t blockNum = GetBlockNum();
  const int32_t outStride = qkvWidth + betaWidth;

  const int32_t rowsPerCore = (numRows + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
  const int32_t rStart = static_cast<int32_t>(blockIdx) * rowsPerCore;
  const int32_t rEnd = (rStart + rowsPerCore <= numRows) ? (rStart + rowsPerCore) : numRows;
  const int32_t rCnt = rEnd - rStart;
  if (rCnt <= 0) {
    return;
  }

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
  // Bind the input and output queues to the same A3 UB tile.
  TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> ubQueue;
  pipe.InitBuffer(ubQueue, 1, kUbBytes);
#else
  TBuf<TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, kUbBytes);
  LocalTensor<bfloat16_t> ubAll = ubBuf.Get<bfloat16_t>();
#endif

  const int32_t rowUbStride = (outStride + kUbAlignElements - 1) / kUbAlignElements * kUbAlignElements;
  const uint16_t qkvBlkLen = static_cast<uint16_t>(qkvWidth >> 4);
  const uint16_t qkvUbGap = static_cast<uint16_t>((rowUbStride - qkvWidth) >> 4);
  const DataCopyPadExtParams<bfloat16_t> padCfg{false, 0, 0, static_cast<bfloat16_t>(0)};

  for (int32_t off = 0; off < rCnt; off += kRowsPerBatch) {
    const int32_t curR = (off + kRowsPerBatch <= rCnt) ? kRowsPerBatch : (rCnt - off);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    LocalTensor<bfloat16_t> ubAll = ubQueue.AllocTensor<bfloat16_t>();
#endif
    const DataCopyParams qkvRdParams{static_cast<uint16_t>(curR), qkvBlkLen, 0, qkvUbGap};
    DataCopy(ubAll[0], qkvGm_[static_cast<int64_t>(rStart + off) * qkvWidth], qkvRdParams);
    // Each BF16 beta row is padded to a DataBlock. The next beta row skips
    // the next row's QKV region, so its gap is qkvWidth / 16 DataBlocks.
    const DataCopyExtParams betaRdParams{static_cast<uint16_t>(curR), static_cast<uint32_t>(betaWidth * 2),
                                         static_cast<uint32_t>((betaRowStride - betaWidth) * 2),
                                         static_cast<decltype(DataCopyExtParams::dstStride)>(qkvWidth / kUbAlignElements),
                                         0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    DataCopyPad(ubAll[qkvWidth], betaGm_[static_cast<int64_t>(rStart + off) * betaRowStride], betaRdParams, padCfg);
    ubQueue.EnQue(ubAll);
    ubAll = ubQueue.DeQue<bfloat16_t>();
#else
    DataCopyPad<bfloat16_t, PaddingMode::Normal>(
        ubAll[qkvWidth], betaGm_[static_cast<int64_t>(rStart + off) * betaRowStride], betaRdParams, padCfg);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
#endif

    // Each source row occupies one 32-byte-aligned block length with no extra
    // gap. DataCopyPad writes only the unpadded bytes to GM.
    const DataCopyExtParams outWrParams{static_cast<uint16_t>(curR), static_cast<uint32_t>(outStride * 2), 0, 0, 0};
    DataCopyPad(outGm_[static_cast<int64_t>(rStart + off) * outStride], ubAll[0], outWrParams);

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    ubQueue.FreeTensor(ubAll);
#else
    if (off + kRowsPerBatch < rCnt) {
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
#endif
  }
}

}  // namespace

extern "C" __global__ __aicore__ void fast_concat_qkv_beta(
    GM_ADDR qkv, GM_ADDR beta, GM_ADDR packed, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(FastConcatQkvBetaTilingData);
  TPipe pipe;
  FastConcatQkvBeta op;
  op.Init(qkv, beta, packed);
  if (TILING_KEY_IS(1)) {
    op.Process(pipe, 384, 4608, 12, 12);
  } else if (TILING_KEY_IS(2)) {
    op.Process(pipe, 384, 4608, 12, 16);
  } else if (TILING_KEY_IS(0)) {
    GET_TILING_DATA(data, tiling);
    op.Process(pipe, data.rows, data.qkvWidth, data.betaWidth, data.betaWidth);
  } else if (TILING_KEY_IS(3)) {
    GET_TILING_DATA(data, tiling);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    op.Process(pipe, data.rows, data.qkvWidth, data.betaWidth, 16);
#else
    op.Process(pipe, data.rows, data.qkvWidth, 12, 16);
#endif
  }
}
