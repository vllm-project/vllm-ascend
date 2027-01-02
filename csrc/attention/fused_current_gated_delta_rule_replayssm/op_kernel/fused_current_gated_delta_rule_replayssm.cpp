/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch22/fused_current_gated_delta_rule_replayssm_arch22.h"
#include "fused_current_gated_delta_rule_replayssm_tiling_data.h"

using namespace AscendC;
using namespace FusedCurrentGatedDeltaRuleReplayssm;

extern "C" __global__ __aicore__ void fused_current_gated_delta_rule_replayssm(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR state, GM_ADDR d_window, GM_ADDR k_window,
    GM_ADDR decay_window, GM_ADDR actual_seq_lengths, GM_ADDR ssm_state_indices, GM_ADDR buf_state_indices,
    GM_ADDR prev_accepted_tokens, GM_ADDR prev_bank, GM_ADDR g, GM_ADDR gk, GM_ADDR a, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR out, GM_ADDR state_out, GM_ADDR d_window_out, GM_ADDR k_window_out, GM_ADDR decay_window_out,
    GM_ADDR workspace, GM_ADDR tiling_gm)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(FusedCurrentGatedDeltaRuleReplayssmTilingData);
    GET_TILING_DATA(tilingData, tiling_gm);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    FusedInitParams initParams{query,
                               key,
                               value,
                               beta,
                               state,
                               d_window,
                               k_window,
                               decay_window,
                               actual_seq_lengths,
                               ssm_state_indices,
                               buf_state_indices,
                               prev_accepted_tokens,
                               prev_bank,
                               g,
                               gk,
                               a,
                               a_log,
                               dt_bias,
                               out,
                               state_out,
                               d_window_out,
                               k_window_out,
                               decay_window_out};
    static_assert(FUSED_TILING_KEY_BF16_STATE == 0UL && FUSED_TILING_KEY_FP32_STATE == 1UL &&
                      FUSED_TILING_KEY_BF16_FAST_GDN == 2UL && FUSED_TILING_KEY_FP32_FAST_GDN == 3UL,
                  "Tiling key constants must match TILING_KEY_IS literal dispatch");
    if (TILING_KEY_IS(3)) {
        FusedReplaySSMArch22<float, true, true> op(&tilingData);
        op.Init(initParams, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        FusedReplaySSMArch22<bfloat16_t, false, true> op(&tilingData);
        op.Init(initParams, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        FusedReplaySSMArch22<float, true, false> op(&tilingData);
        op.Init(initParams, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        FusedReplaySSMArch22<bfloat16_t, false, false> op(&tilingData);
        op.Init(initParams, &pipe);
        op.Process();
    }
}
