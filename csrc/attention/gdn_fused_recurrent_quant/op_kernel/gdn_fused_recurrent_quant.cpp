/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_fused_recurrent_quant.cpp
 * \brief Kernel entry. GM_ADDR order follows the op def:
 *        inputs (query, key, value, beta, state, state_scale, actual_seq_lengths,
 *        ssm_state_indices, g, gk, num_accepted_tokens)
 *        then outputs (out, state, state_scale), workspace, tiling.
 *        state/state_scale are in-place: the executor maps finalState/finalScale
 *        to the same buffers as initState/initScale.
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#error "arch35 (310) variant not built in node 2.2; target is ascend910b only"
#endif
#include "gdn_fused_recurrent_quant.h"

#include "gdn_fused_recurrent_quant_tiling_data.h"

using namespace AscendC;
using namespace GdnFusedRecurrentQuant;

extern "C" __global__ __aicore__ void gdn_fused_recurrent_quant(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR state, GM_ADDR stateScale, GM_ADDR cuSeqlens,
    GM_ADDR ssmStateIndices, GM_ADDR g, GM_ADDR gk, GM_ADDR numAcceptedTokens, GM_ADDR out, GM_ADDR stateOut,
    GM_ADDR stateScaleOut, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(GdnFusedRecurrentQuantTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    RGDRQ op(&tilingData);
    RGDRQInitParams initParams{query, key, value, g, gk, beta, state, stateScale, cuSeqlens, ssmStateIndices,
                               numAcceptedTokens, out, stateOut, stateScaleOut, workspaceGM};
    op.Init(initParams, &pipe);
    op.Process();
}
