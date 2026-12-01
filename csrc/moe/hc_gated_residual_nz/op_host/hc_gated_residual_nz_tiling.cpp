// SPDX-License-Identifier: Apache-2.0
#include "hc_gated_residual_nz_tiling.h"

#include <algorithm>
#include <cstring>

#include "err/ops_err.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

namespace {
constexpr size_t INPUT_X_IDX = 0;
constexpr size_t INPUT_W_DOWN_NZ_IDX = 1;
constexpr size_t INPUT_W_UP_NZ_IDX = 2;
constexpr size_t INPUT_GAMMA_IDX = 3;
constexpr size_t INPUT_PREV_OUT_IDX = 4;
constexpr size_t INPUT_PREV_INJECT_IDX = 5;

constexpr size_t ATTR_EPS_IDX = 0;
constexpr size_t ATTR_CHANNELS_IDX = 1;
constexpr size_t ATTR_LOWRANK_IDX = 2;
constexpr size_t ATTR_USE_COMBINE_IDX = 3;
constexpr size_t ATTR_FUSE_COMBINE_IDX = 4;
constexpr size_t ATTR_HAS_PREV_INJECT_IDX = 5;

constexpr uint64_t SYS_WORKSPACE_SIZE = 16777216ULL;
constexpr uint64_t SAFETY_WS_PAD = 4096ULL;
} // namespace

void HcGatedResidualNzTiling::InitCompileInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context_->GetNodeName(), "platformInfoPtr is null");
        return;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
}

ge::graphStatus HcGatedResidualNzTiling::GetPlatformInfo()
{
    OP_CHECK_IF(compileInfo_.aicNum < 16 || compileInfo_.aivNum < 32 || compileInfo_.ubSize == 0,
                OP_LOGE(context_->GetNodeName(), "Unsupported platform info: aic=%lu aiv=%lu ub=%lu",
                        static_cast<unsigned long>(compileInfo_.aicNum),
                        static_cast<unsigned long>(compileInfo_.aivNum),
                        static_cast<unsigned long>(compileInfo_.ubSize)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HcGatedResidualNzTiling::GetShapeAttrsInfo()
{
    const auto* xShapePtr = context_->GetInputShape(INPUT_X_IDX);
    const auto* wDownShapePtr = context_->GetInputShape(INPUT_W_DOWN_NZ_IDX);
    const auto* wUpShapePtr = context_->GetInputShape(INPUT_W_UP_NZ_IDX);
    const auto* gammaShapePtr = context_->GetInputShape(INPUT_GAMMA_IDX);
    OP_CHECK_IF(xShapePtr == nullptr || wDownShapePtr == nullptr || wUpShapePtr == nullptr || gammaShapePtr == nullptr,
                OP_LOGE(context_->GetNodeName(), "Null input shape"), return ge::GRAPH_FAILED);

    const auto& xShape = xShapePtr->GetOriginShape();
    OP_CHECK_IF(xShape.GetDimNum() != 2, OP_LOGE(context_->GetNodeName(), "x must be 2D [M, D]"),
                return ge::GRAPH_FAILED);
    const int64_t m = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    OP_CHECK_IF(m < 0 || m > 512 || d != 10240,
                OP_LOGE(context_->GetNodeName(), "Unsupported [M, D]=[%ld, %ld]", m, d),
                return ge::GRAPH_FAILED);
    const auto& gammaShape = gammaShapePtr->GetOriginShape();
    OP_CHECK_IF(gammaShape.GetDimNum() != 1 || gammaShape.GetDim(0) != d,
                OP_LOGE(context_->GetNodeName(), "gamma must be 1D [D]"),
                return ge::GRAPH_FAILED);

    const auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "attrs is null"), return ge::GRAPH_FAILED);
    const float* epsPtr = attrs->GetAttrPointer<float>(ATTR_EPS_IDX);
    const int64_t* channelsPtr = attrs->GetAttrPointer<int64_t>(ATTR_CHANNELS_IDX);
    const int64_t* lowrankPtr = attrs->GetAttrPointer<int64_t>(ATTR_LOWRANK_IDX);
    const bool* useCombinePtr = attrs->GetAttrPointer<bool>(ATTR_USE_COMBINE_IDX);
    const bool* fuseCombinePtr = attrs->GetAttrPointer<bool>(ATTR_FUSE_COMBINE_IDX);
    const bool* hasPrevInjectPtr = attrs->GetAttrPointer<bool>(ATTR_HAS_PREV_INJECT_IDX);

    const float eps = epsPtr != nullptr ? *epsPtr : 1e-6f;
    const int64_t channels = channelsPtr != nullptr ? *channelsPtr : 4;
    const int64_t lowrank = lowrankPtr != nullptr ? *lowrankPtr : 320;
    const bool useCombine = useCombinePtr != nullptr ? *useCombinePtr : true;
    const bool fuseCombine = fuseCombinePtr != nullptr ? *fuseCombinePtr : false;
    const bool hasPrevInject = hasPrevInjectPtr != nullptr ? *hasPrevInjectPtr : false;

    OP_CHECK_IF(channels != 4 || lowrank != 320,
                OP_LOGE(context_->GetNodeName(), "Expected channels=4 lowrank=320, got %ld %ld", channels, lowrank),
                return ge::GRAPH_FAILED);

    uint32_t wDownNAligned = 0;
    const auto& wDownStorage = wDownShapePtr->GetStorageShape();
    const auto& wDownOrigin = wDownShapePtr->GetOriginShape();
    if (wDownStorage.GetDimNum() == 4) {
        // FRACTAL_NZ storage shape for [N, K] BF16 is [K1, N1, 16, 16]
        OP_CHECK_IF(wDownStorage.GetDim(0) * 16 != d || wDownStorage.GetDim(2) != 16 || wDownStorage.GetDim(3) != 16,
                    OP_LOGE(context_->GetNodeName(), "Unexpected w_down_nz 4D storage shape"),
                    return ge::GRAPH_FAILED);
        wDownNAligned = static_cast<uint32_t>(wDownStorage.GetDim(1) * 16);
    } else if (wDownOrigin.GetDimNum() == 2) {
        OP_CHECK_IF(wDownOrigin.GetDim(1) != d,
                    OP_LOGE(context_->GetNodeName(), "Unexpected w_down_nz 2D shape"),
                    return ge::GRAPH_FAILED);
        wDownNAligned = HcAlignUp(static_cast<uint32_t>(wDownOrigin.GetDim(0)), 16u);
    } else {
        OP_LOGE(context_->GetNodeName(), "Unsupported w_down_nz rank=%zu", wDownStorage.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    const auto& wUpStorage = wUpShapePtr->GetStorageShape();
    const auto& wUpOrigin = wUpShapePtr->GetOriginShape();
    if (wUpStorage.GetDimNum() == 4) {
        OP_CHECK_IF(wUpStorage.GetDim(0) * 16 != lowrank ||
                        wUpStorage.GetDim(1) * 16 != d ||
                        wUpStorage.GetDim(2) != 16 || wUpStorage.GetDim(3) != 16,
                    OP_LOGE(context_->GetNodeName(), "Unexpected w_up_nz 4D storage shape"),
                    return ge::GRAPH_FAILED);
    } else if (wUpOrigin.GetDimNum() == 2) {
        OP_CHECK_IF(wUpOrigin.GetDim(0) != d || wUpOrigin.GetDim(1) != lowrank,
                    OP_LOGE(context_->GetNodeName(), "Unexpected w_up_nz 2D shape"),
                    return ge::GRAPH_FAILED);
    }

    const uint32_t requiredCols = useCombine ? static_cast<uint32_t>(lowrank + channels) : static_cast<uint32_t>(lowrank);
    OP_CHECK_IF(wDownNAligned < HcAlignUp(requiredCols, 16u),
                OP_LOGE(context_->GetNodeName(), "w_down_nz cols %u < required %u", wDownNAligned, requiredCols),
                return ge::GRAPH_FAILED);

    if (fuseCombine && m > 0) {
        const auto* prevOutShapePtr = context_->GetInputShape(INPUT_PREV_OUT_IDX);
        OP_CHECK_IF(prevOutShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "prev_out shape null"),
                    return ge::GRAPH_FAILED);
        const auto& prevOutShape = prevOutShapePtr->GetOriginShape();
        OP_CHECK_IF(prevOutShape.GetDimNum() != 2 || prevOutShape.GetDim(0) != m ||
                        prevOutShape.GetDim(1) != d / channels,
                    OP_LOGE(context_->GetNodeName(), "Invalid prev_out shape"),
                    return ge::GRAPH_FAILED);
        if (hasPrevInject) {
            const auto* prevInjShapePtr = context_->GetInputShape(INPUT_PREV_INJECT_IDX);
            OP_CHECK_IF(prevInjShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "prev_inject shape null"),
                        return ge::GRAPH_FAILED);
            const auto& prevInjShape = prevInjShapePtr->GetOriginShape();
            OP_CHECK_IF(prevInjShape.GetDimNum() != 2 || prevInjShape.GetDim(0) != m ||
                            prevInjShape.GetDim(1) != channels,
                        OP_LOGE(context_->GetNodeName(), "Invalid prev_inject shape"),
                        return ge::GRAPH_FAILED);
        }
    }

    std::memset(&tilingData_, 0, sizeof(tilingData_));
    tilingData_.B = 1;
    tilingData_.S = m;
    tilingData_.M = static_cast<uint32_t>(m);
    tilingData_.D = static_cast<uint32_t>(d);
    tilingData_.R = static_cast<uint32_t>(lowrank);
    tilingData_.C = static_cast<uint32_t>(channels);
    tilingData_.H = static_cast<uint32_t>(d / channels);
    tilingData_.szT = 2u;
    tilingData_.useCombine = useCombine ? 1u : 0u;
    tilingData_.hasGamma = 1u;
    tilingData_.eps = eps;
    tilingData_.smallN = 1u;
    tilingData_.splitkFactor = 10u;
    tilingData_.nConcat = requiredCols;
    tilingData_.nWs = HcAlignUp(requiredCols, 16u);
    tilingData_.nWsGate = useCombine ? 16u : 0u;
    tilingData_.needBackward = 0u;
    tilingData_.fuseCombine = fuseCombine ? 1u : 0u;
    tilingData_.hasPrevInject = (fuseCombine && hasPrevInject) ? 1u : 0u;
    tilingData_.wDownNAligned = wDownNAligned;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HcGatedResidualNzTiling::DoOpTiling()
{
    const uint32_t m = tilingData_.M;
    tilingData_.usedAic = static_cast<uint32_t>(std::min<uint64_t>(compileInfo_.aicNum, 20UL));
    if (m <= 64u) {
        tilingKey_ = TILING_KEY_HC_NZ_SMALL_64;
        tilingData_.mTask = 64u;
        tilingData_.taskNum = m == 0u ? 0u : 1u;
        tilingData_.L1M0 = 64u;
    } else if (m <= 128u) {
        tilingKey_ = TILING_KEY_HC_NZ_WAVE_128;
        tilingData_.mTask = 64u;
        tilingData_.taskNum = (m + 63u) / 64u;
        tilingData_.L1M0 = 64u;
    } else {
        tilingKey_ = TILING_KEY_HC_NZ_DIRECT_512;
        tilingData_.mTask = 128u;
        tilingData_.taskNum = (m + 127u) / 128u;
        tilingData_.L1M0 = 128u;
    }
    tilingData_.L1N0 = 160u;
    tilingData_.L1M1 = 128u;
    tilingData_.L1N1 = HC_L1N1;
    tilingData_.tilingKey = static_cast<uint32_t>(tilingKey_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HcGatedResidualNzTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t HcGatedResidualNzTiling::GetTilingKey() const
{
    return tilingKey_;
}

ge::graphStatus HcGatedResidualNzTiling::GetWorkspaceSize()
{
    if (tilingData_.M == 0u) {
        workspaceSize_ = SYS_WORKSPACE_SIZE;
    } else {
        workspaceSize_ = SYS_WORKSPACE_SIZE + static_cast<uint64_t>(HcNzUserWorkspaceBytes(tilingData_)) + SAFETY_WS_PAD;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HcGatedResidualNzTiling::PostTiling()
{
    const uint32_t blockDim = tilingData_.M == 0u ? 1u : tilingData_.usedAic;
    OP_CHECK_IF(context_->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "SetBlockDim failed"), return ge::GRAPH_FAILED);

    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData->GetData());

    constexpr size_t tilingDataSize = sizeof(HcGatedResidualNzTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < tilingDataSize,
                OP_LOGE(context_->GetNodeName(), "raw tiling capacity %zu < %zu",
                        rawTilingData->GetCapacity(), tilingDataSize),
                return ge::GRAPH_FAILED);

    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData_, tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed: %d", ret);
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(tilingDataSize);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(context_->GetNodeName(), "workspaces is null"),
                return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
