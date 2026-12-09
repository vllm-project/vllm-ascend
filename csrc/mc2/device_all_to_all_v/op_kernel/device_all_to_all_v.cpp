// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#include "kernel_operator.h"
#include "lib/hccl/hccl.h"
#include "device_all_to_all_v_tiling.h"

namespace {
constexpr uint32_t MAX_EP_SIZE = 128;
constexpr uint32_t COUNT_VECTORS = 4;
}  // namespace

extern "C" __global__ __aicore__ void device_all_to_all_v(GM_ADDR sendData, GM_ADDR rowCountsAndOffsets,
                                                          GM_ADDR recvData, GM_ADDR workspace, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(DeviceAllToAllVTilingData);
  KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA_WITH_STRUCT(DeviceAllToAllVTilingData, tiling, tilingGM);
  if (AscendC::GetBlockIdx() != 0) {
    return;
  }

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> countBuffer;
  pipe.InitBuffer(countBuffer, COUNT_VECTORS * MAX_EP_SIZE * sizeof(uint64_t));
  auto local = countBuffer.Get<uint64_t>();
  AscendC::GlobalTensor<uint64_t> global;
  global.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rowCountsAndOffsets));
  // Four vectors make the transfer a multiple of 32 bytes for every EP size.
  AscendC::DataCopy(local, global, COUNT_VECTORS * tiling.rankSize);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

  uint64_t sendCounts[MAX_EP_SIZE];
  uint64_t sendOffsets[MAX_EP_SIZE];
  uint64_t recvCounts[MAX_EP_SIZE];
  uint64_t recvOffsets[MAX_EP_SIZE];
  for (uint32_t rank = 0; rank < tiling.rankSize; ++rank) {
    sendCounts[rank] = local.GetValue(rank) * tiling.rowWidth;
    sendOffsets[rank] = local.GetValue(tiling.rankSize + rank) * tiling.rowWidth;
    recvCounts[rank] = local.GetValue(2 * tiling.rankSize + rank) * tiling.rowWidth;
    recvOffsets[rank] = local.GetValue(3 * tiling.rankSize + rank) * tiling.rowWidth;
  }

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU> hccl;
#else
  AscendC::Hccl hccl;
#endif
  hccl.InitV2(AscendC::GetHcclContext<0>(), &tiling);
  hccl.SetCcTilingV2(offsetof(DeviceAllToAllVTilingData, mc2CcTiling));
  auto dtype = static_cast<AscendC::HcclDataType>(tiling.dataType);
  auto handle =
      hccl.AlltoAllV<true>(sendData, sendCounts, sendOffsets, dtype, recvData, recvCounts, recvOffsets, dtype);
  hccl.Wait(handle);
  hccl.Finalize();
}
