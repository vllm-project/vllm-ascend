// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "arch22/lightning_indexer_v2_kernel_arch22.h"

using namespace LIV2Kernel;

extern "C" __global__ __aicore__ void vllm_ascend_lightning_indexer_v2(
    GM_ADDR q, GM_ADDR k, GM_ADDR w, GM_ADDR cuSeqlensQ, GM_ADDR sequsedK, GM_ADDR blockTable,
    GM_ADDR visibleLengths, GM_ADDR sparseIndices, GM_ADDR sparseValues, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    using Traits = LIV2Type<DTYPE_Q, DTYPE_K, int32_t, float, uint32_t, true,
                            LI_V2_LAYOUT::TND, LI_V2_LAYOUT::PA_BBND, true>;
    LightningIndexerV2Kernel<Traits> op;
    op.Init(q, k, w, cuSeqlensQ, sequsedK, blockTable, visibleLengths, sparseIndices, sparseValues,
            GetUserWorkspace(workspace), &tilingData, &pipe);
    op.Process();
}
