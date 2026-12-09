// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "tiling/hccl/hccl_tiling.h"
#include "hccl/hccl_types.h"
#include "../op_kernel/device_all_to_all_v_tiling.h"

namespace optiling {
constexpr uint32_t MAX_EP_SIZE = 128;
constexpr uint32_t COUNT_VECTORS = 4;
constexpr uint8_t COMM_ENGINE_AICPU = 0;
// Mc2CcTilingConfig uses HcclCommConfig::hcclOpExpansionMode values,
// not AscendC::HcclServerType or the Hcomm CommEngine enum.
constexpr uint8_t COMM_ENGINE_CCU_SCHED = 6;

static ge::graphStatus TilingDeviceAllToAllV(gert::TilingContext* context) {
  auto attrs = context->GetAttrs();
  auto group = attrs->GetAttrPointer<char>(0);
  auto rankSize = attrs->GetAttrPointer<int64_t>(1);
  auto recvCapacity = attrs->GetAttrPointer<int64_t>(2);
  auto input = context->GetInputShape(0);
  auto counts = context->GetInputShape(1);
  auto descriptor = context->GetInputDesc(0);
  if (group == nullptr || rankSize == nullptr || recvCapacity == nullptr || input == nullptr || counts == nullptr ||
      descriptor == nullptr || *rankSize < 1 || *rankSize > MAX_EP_SIZE || *recvCapacity < 1 ||
      input->GetStorageShape().GetDimNum() != 2 || counts->GetStorageShape().GetDimNum() != 2 ||
      counts->GetStorageShape().GetDim(0) != COUNT_VECTORS || counts->GetStorageShape().GetDim(1) != *rankSize) {
    return ge::GRAPH_FAILED;
  }
  auto tiling = context->GetTilingData<DeviceAllToAllVTilingData>();
  tiling->rankSize = static_cast<uint32_t>(*rankSize);
  tiling->rowWidth = static_cast<uint32_t>(input->GetStorageShape().GetDim(1));
  switch (descriptor->GetDataType()) {
    case ge::DT_BF16:
      tiling->dataType = HCCL_DATA_TYPE_BFP16;
      break;
    case ge::DT_FLOAT16:
      tiling->dataType = HCCL_DATA_TYPE_FP16;
      break;
    case ge::DT_FLOAT:
      tiling->dataType = HCCL_DATA_TYPE_FP32;
      break;
    case ge::DT_INT64:
      tiling->dataType = HCCL_DATA_TYPE_INT64;
      break;
    default:
      return ge::GRAPH_FAILED;
  }
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const bool useCcu = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
  // Match the kernel's server type. A5 requires CCU resources, while A3 retains AICPU.
  const uint8_t commEngine = useCcu ? COMM_ENGINE_CCU_SCHED : COMM_ENGINE_AICPU;
  const uint8_t dataType = useCcu ? static_cast<uint8_t>(tiling->dataType) : 0;
  AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_ALLTOALLV, "AlltoAll=level0:fullmesh;level1:pairwise", 0,
                                 dataType, dataType, commEngine);
  if (config.GetTiling(tiling->mc2InitTiling) != 0 || config.GetTiling(tiling->mc2CcTiling) != 0) {
    return ge::GRAPH_FAILED;
  }
  context->SetBlockDim(1);
  context->SetTilingKey(0);
  context->GetRawTilingData()->SetDataSize(sizeof(DeviceAllToAllVTilingData));
  context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

struct DeviceAllToAllVCompileInfo {};
static ge::graphStatus ParseDeviceAllToAllV(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(DeviceAllToAllV)
    .Tiling(TilingDeviceAllToAllV)
    .TilingParse<DeviceAllToAllVCompileInfo>(ParseDeviceAllToAllV);
}  // namespace optiling
