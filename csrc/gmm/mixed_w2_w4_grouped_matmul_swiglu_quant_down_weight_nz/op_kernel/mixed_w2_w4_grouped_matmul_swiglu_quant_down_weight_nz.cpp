/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tensor.h"
#include "kernel_tiling/kernel_tiling.h"

#include "arch35/mx_scale_window.h"
#include "arch35/routed_row_bounds.h"
#include "arch35/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_route.h"
#include "arch35/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_tiling_data.h"

#if defined(__DAV_C310_VEC__)
// Define the shared Post implementation at global scope before namespaced components.
#include "arch35/swiglu_quant_common.h"
#endif

#if defined(__DAV_C310_CUBE__)
namespace GateW2Component {
#include "arch35/components/gate_w2/gate_w2_aic_impl.h"
} // namespace GateW2Component
namespace GateW4Component {
#include "arch35/components/gate_w4/gate_w4_aic_impl.h"
} // namespace GateW4Component
namespace DownW2Component {
#include "arch35/components/down_w2/down_w2_aic_impl.h"
} // namespace DownW2Component
namespace DownW4Component {
#include "arch35/components/down_w4/down_w4_aic_impl.h"
} // namespace DownW4Component
#elif defined(__DAV_C310_VEC__)
namespace GateW2Component {
#include "arch35/components/gate_w2/gate_w2_aiv_impl.h"
} // namespace GateW2Component
namespace GateW4Component {
#include "arch35/components/gate_w4/gate_w4_aiv_impl.h"
} // namespace GateW4Component
namespace DownW2Component {
#include "arch35/components/down_w2/down_w2_aiv_impl.h"
} // namespace DownW2Component
namespace DownW4Component {
#include "arch35/components/down_w4/down_w4_aiv_impl.h"
} // namespace DownW4Component
#endif

using namespace AscendC;
using namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz;

namespace {
constexpr uint64_t COMPONENT_ARRIVE_EVENT = 6;
constexpr uint64_t COMPONENT_RELEASE_EVENT = 7;

#if defined(__DAV_C310_CUBE__)
__aicore__ inline void ComponentBarrier()
{
    AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(COMPONENT_ARRIVE_EVENT);
    AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(COMPONENT_ARRIVE_EVENT + 16);
    AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(COMPONENT_RELEASE_EVENT);
    AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(COMPONENT_RELEASE_EVENT + 16);
}
#elif defined(__DAV_C310_VEC__)
__aicore__ inline void ComponentBarrier()
{
    AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(COMPONENT_ARRIVE_EVENT);
    AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(COMPONENT_RELEASE_EVENT);
}
#endif
} // namespace

extern "C" __global__ __aicore__ void mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(
    GM_ADDR x, GM_ADDR gateUpWeight, GM_ADDR gateUpWeightAux, GM_ADDR gateUpNormScale, GM_ADDR downWeight,
    GM_ADDR downWeightAux, GM_ADDR downNormScale, GM_ADDR xScale, GM_ADDR groupList, GM_ADDR isGateUpWeightW4,
    GM_ADDR isDownWeightW4, GM_ADDR output, GM_ADDR intermediateScale, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz::TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GET_TILING_DATA_MEMBER(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz::TilingData, header, tilingHeader, tiling);
    const TilingDataHeader* header = &tilingHeader;
    if (header->magic != TILING_MAGIC || header->version != TILING_VERSION || header->totalBytes != TILING_BYTES) {
        return;
    }
    __gm__ uint8_t* tilingBase = (__gm__ uint8_t*)tiling;
    __gm__ uint8_t* userWorkspace = (__gm__ uint8_t*)GetUserWorkspace(workspace);
    GM_ADDR quantizedHidden = userWorkspace + header->quantizedHiddenOffset;
    GM_ADDR hiddenScale = intermediateScale;

    const uint64_t expertCount = header->expertCount;
    const uint64_t k = header->k;
    const uint64_t n = header->n;
    const uint64_t d = header->d;
    const uint64_t stageMask = header->stageMask;
    GlobalTensor<int64_t> counts;
    counts.SetGlobalBuffer((__gm__ int64_t*)groupList);
    uint64_t liveRows = 0;
    if (!CheckRoutedRowBounds(counts, expertCount, header->m, liveRows)) {
#if defined(__DAV_C310_VEC__)
        // Fail closed without reading/writing routed activations out of bounds.
        // All cores observe the same immutable counts; one writes diagnostics.
        if (GetBlockIdx() == 0 && GetSubBlockIdx() == 0) {
            GlobalTensor<uint8_t> invalidScale;
            invalidScale.SetGlobalBuffer((__gm__ uint8_t*)intermediateScale);
            for (uint64_t index = 0; index < header->hiddenScaleBytes; ++index) {
                invalidScale.SetValue(index, static_cast<uint8_t>(255));
            }
            DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(invalidScale);
        }
#endif
        return;
    }
    if (liveRows == 0) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    if ((stageMask & STAGE_GATE_W2) != 0) {
        GateW2Component::ComponentKernel component;
        component.Init(expertCount, k, n, groupList, x, xScale, gateUpWeight, gateUpWeightAux, gateUpNormScale,
                       quantizedHidden, hiddenScale, tilingBase + GATE_W2_TILING_OFFSET, isGateUpWeightW4);
        component.Process();
    }
    if ((stageMask & STAGE_GATE_MASK) == STAGE_GATE_MASK) {
        ComponentBarrier();
    }
    if ((stageMask & STAGE_GATE_W4) != 0) {
        GateW4Component::ComponentKernel component;
        component.Init(expertCount, k, n, groupList, x, xScale, gateUpWeight, gateUpWeightAux, quantizedHidden,
                       hiddenScale, tilingBase + GATE_W4_TILING_OFFSET, isGateUpWeightW4);
        component.Process();
    }

    AscendC::SyncAll<false>();

    if ((stageMask & STAGE_DOWN_W2) != 0) {
        DownW2Component::ComponentKernel component;
        component.Init(expertCount, n / 2, d, groupList, quantizedHidden, hiddenScale, downWeight, downWeightAux,
                       downNormScale, output, tilingBase + DOWN_W2_TILING_OFFSET, isDownWeightW4);
        component.Process();
    }
    if ((stageMask & STAGE_DOWN_MASK) == STAGE_DOWN_MASK) {
        ComponentBarrier();
    }
    if ((stageMask & STAGE_DOWN_W4) != 0) {
        DownW4Component::ComponentKernel component;
        component.Init(expertCount, n / 2, d, groupList, quantizedHidden, hiddenScale, downWeight, downWeightAux,
                       output, tilingBase + DOWN_W4_TILING_OFFSET, isDownWeightW4);
        component.Process();
    }
#elif defined(__DAV_C310_VEC__)
    if ((stageMask & STAGE_GATE_W2) != 0) {
        GateW2Component::ComponentKernel component;
        component.Init(expertCount, k, n, groupList, x, xScale, gateUpWeight, gateUpWeightAux, gateUpNormScale,
                       quantizedHidden, hiddenScale, tilingBase + GATE_W2_TILING_OFFSET, isGateUpWeightW4,
                       header->swigluVariant);
        component.Process();
    }
    if ((stageMask & STAGE_GATE_MASK) == STAGE_GATE_MASK) {
        ComponentBarrier();
    }
    if ((stageMask & STAGE_GATE_W4) != 0) {
        GateW4Component::ComponentKernel component;
        component.Init(expertCount, k, n, groupList, x, xScale, gateUpWeight, gateUpWeightAux, quantizedHidden,
                       hiddenScale, tilingBase + GATE_W4_TILING_OFFSET, isGateUpWeightW4, header->swigluVariant);
        component.Process();
    }

    AscendC::SyncAll<false>();

    if ((stageMask & STAGE_DOWN_W2) != 0) {
        DownW2Component::ComponentKernel component;
        component.Init(expertCount, n / 2, d, groupList, quantizedHidden, hiddenScale, downWeight, downWeightAux,
                       downNormScale, output, tilingBase + DOWN_W2_TILING_OFFSET, isDownWeightW4);
        component.Process();
    }
    if ((stageMask & STAGE_DOWN_MASK) == STAGE_DOWN_MASK) {
        ComponentBarrier();
    }
    if ((stageMask & STAGE_DOWN_W4) != 0) {
        DownW4Component::ComponentKernel component;
        component.Init(expertCount, n / 2, d, groupList, quantizedHidden, hiddenScale, downWeight, downWeightAux,
                       output, tilingBase + DOWN_W4_TILING_OFFSET, isDownWeightW4);
        component.Process();
    }
#endif
}
