#include "kernel_operator.h"
#include "a5_quant_lightning_indexer_sorted_tiling.h"

using QLITilingData = A5QuantLightningIndexerSortedTilingData;
#include "vendor/quant_lightning_indexer/arch35/quant_lightning_indexer_kernel_arch35.h"

extern "C" __global__ __aicore__ void a5_quant_lightning_indexer_sorted(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR weights,
    GM_ADDR queryDequantScale,
    GM_ADDR keyDequantScale,
    GM_ADDR actualSeqLengthsQuery,
    GM_ADDR actualSeqLengthsKey,
    GM_ADDR blockTable,
    GM_ADDR sortedIndices,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(A5QuantLightningIndexerSortedTilingData);
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe pipe;
    using SortedQliType = QLICommon::QLIType<
        fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
        QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND,
        bfloat16_t, float32_t, float32_t, uint16_t>;
    QLIKernel::QuantLightningIndexerKernel<SortedQliType> op;
    op.Init(
        query, key, weights, queryDequantScale, keyDequantScale,
        actualSeqLengthsQuery, actualSeqLengthsKey, blockTable,
        sortedIndices, GetUserWorkspace(workspace), &tilingData, &pipe);
    op.Process();
}
