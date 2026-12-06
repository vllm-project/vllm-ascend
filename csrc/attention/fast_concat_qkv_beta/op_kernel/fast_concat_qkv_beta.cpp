// SPDX-License-Identifier: Apache-2.0
#include "fast_concat_qkv_beta.h"
#include "fast_concat_qkv_beta_tiling_data.h"
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;
using qkv_beta_concat::kRowsPerBatch;
using qkv_beta_concat::kUbAlignElements;
using qkv_beta_concat::kUbBytes;

static __aicore__ inline void RunFastConcatQkvBeta(
    GM_ADDR qkv, GM_ADDR beta, GM_ADDR packed, int32_t numRows, int32_t qkvWidth, int32_t betaWidth) {

  const uint32_t blockIdx = GetBlockIdx();
  const uint32_t blockNum = GetBlockNum();
  const int32_t outStride = qkvWidth + betaWidth;  // 4620

  const int32_t rowsPerCore = (numRows + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
  const int32_t rStart = static_cast<int32_t>(blockIdx) * rowsPerCore;
  const int32_t rEnd = (rStart + rowsPerCore <= numRows) ? (rStart + rowsPerCore) : numRows;
  const int32_t rCnt = rEnd - rStart;
  if (rCnt <= 0) {
    return;
  }

  GlobalTensor<bfloat16_t> qkvGm, betaGm, outGm;
  qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
  betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(beta));
  outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, kUbBytes);
  LocalTensor<bfloat16_t> ubAll = ubBuf.Get<bfloat16_t>();

  const int32_t rowUbStride = (outStride + kUbAlignElements - 1) / kUbAlignElements * kUbAlignElements;
  const uint16_t qkvBlkLen = static_cast<uint16_t>(qkvWidth >> 4);                 // 288
  const uint16_t qkvUbGap = static_cast<uint16_t>((rowUbStride - qkvWidth) >> 4);  // 1 block = 32B
  const DataCopyPadExtParams<bfloat16_t> padCfg{false, 0, 0, static_cast<bfloat16_t>(0)};

  for (int32_t off = 0; off < rCnt; off += kRowsPerBatch) {
    const int32_t curR = (off + kRowsPerBatch <= rCnt) ? kRowsPerBatch : (rCnt - off);
    // 1. Single 2D DataCopy for ALL curR rows of qkv!
    const DataCopyParams qkvRdParams{static_cast<uint16_t>(curR), qkvBlkLen, 0, qkvUbGap};
    DataCopy(ubAll[0], qkvGm[static_cast<int64_t>(rStart + off) * qkvWidth], qkvRdParams);
    // Each BF16 beta row is padded to a DataBlock. The next beta row skips
    // the next row's QKV region, so its gap is qkvWidth / 16 DataBlocks.
    const DataCopyExtParams betaRdParams{static_cast<uint16_t>(curR), static_cast<uint32_t>(betaWidth * 2), 0,
                                         qkvWidth / kUbAlignElements, 0};
    DataCopyPad<bfloat16_t, PaddingMode::Normal>(
        ubAll[qkvWidth], betaGm[static_cast<int64_t>(rStart + off) * betaWidth], betaRdParams, padCfg);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

    // 3. Single 2D DataCopyPad for ALL curR rows of packed output! (srcStride=0 since rowUbStride == ceil16(outStride))
    const DataCopyExtParams outWrParams{static_cast<uint16_t>(curR), static_cast<uint32_t>(outStride * 2), 0, 0, 0};
    DataCopyPad(outGm[static_cast<int64_t>(rStart + off) * outStride], ubAll[0], outWrParams);

    if (off + kRowsPerBatch < rCnt) {
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
  }
}

extern "C" __global__ __aicore__ void fast_concat_qkv_beta(
    GM_ADDR qkv, GM_ADDR beta, GM_ADDR packed, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(FastConcatQkvBetaTilingData);
  if (TILING_KEY_IS(1)) {
    RunFastConcatQkvBeta(qkv, beta, packed, 384, 4608, 12);
  } else if (TILING_KEY_IS(0)) {
    GET_TILING_DATA(data, tiling);
    RunFastConcatQkvBeta(qkv, beta, packed, data.rows, data.qkvWidth, data.betaWidth);
  }
}
