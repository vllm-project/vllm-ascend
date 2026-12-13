// SPDX-License-Identifier: Apache-2.0
#include "recurrent.h"

extern "C" __global__ __aicore__ void chunk_gdn_prepare(GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR g, GM_ADDR beta, GM_ADDR workspace, chunk_gdn::Params p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    chunk_gdn::Prepare op;
    op.Run(q, k, v, g, beta, workspace, p);
}
extern "C" __global__ __aicore__ void chunk_gdn_recurrent(GM_ADDR state, GM_ADDR z, GM_ADDR weight,
    GM_ADDR output, GM_ADDR final, GM_ADDR workspace, chunk_gdn::Params p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    chunk_gdn::Recurrent(state, z, weight, output, final, workspace, p);
}
