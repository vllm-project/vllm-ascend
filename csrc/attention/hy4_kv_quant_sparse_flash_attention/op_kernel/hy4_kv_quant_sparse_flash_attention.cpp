// SPDX-License-Identifier: Apache-2.0
#include "hy4_kv_quant_sparse_flash_attention_tiling_data.h"
#include "qsfa_a5_bsnd_kernel.h"

extern "C" __global__ __aicore__ void hy4_kv_quant_sparse_flash_attention(
    GM_ADDR query, GM_ADDR kv, GM_ADDR sparseIndices, GM_ADDR sinks, GM_ADDR actualSeqLengthsKV,
    GM_ADDR dflyKv, GM_ADDR blockTable, GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR tiling) {
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Hy4QsfaTilingData);
    GET_TILING_DATA_WITH_STRUCT(Hy4QsfaTilingData, data, tiling);
    TPipe pipe;
    auto user = GetUserWorkspace(workspace);
    if (TILING_KEY_IS(4)) {
        qsfa_a5_bsnd::Run<true, false, qsfa_a5_bsnd::Heads, 2048, 1, true, true>(
            query, kv, sparseIndices, nullptr, attentionOut, user, data.batch, data.queryRows, data.kvRows,
            data.scale, sinks, nullptr, qsfa_a5_bsnd::RecordBytes, qsfa_a5_bsnd::Heads,
            blockTable, data.physicalPages, data.tableColumns, data.pageSize, data.pageMultiplier);
    } else if (TILING_KEY_IS(3)) {
        qsfa_a5_bsnd::Run<true, false, qsfa_a5_bsnd::Heads, qsfa_a5_bsnd::MaxPagedIndexWidth, 1, true>(
            query, kv, sparseIndices, actualSeqLengthsKV, attentionOut, user, data.batch, data.queryRows, data.kvRows,
            data.scale, sinks, nullptr, qsfa_a5_bsnd::RecordBytes, qsfa_a5_bsnd::Heads,
            blockTable, data.physicalPages, data.tableColumns, data.pageSize, data.pageMultiplier, data.indexWidth);
    } else if (TILING_KEY_IS(5)) {
        qsfa_a5_bsnd::Run<true, false, qsfa_a5_bsnd::Heads, 512, 2>(
            query, kv, sparseIndices, actualSeqLengthsKV, attentionOut, user, data.batch, data.queryRows, data.kvRows,
            data.scale, sinks);
    } else if (TILING_KEY_IS(2)) {
        if (data.queryHeads == qsfa_a5_bsnd::Heads) {
            qsfa_a5_bsnd::Run<true, true>(query, kv, sparseIndices, nullptr, attentionOut, user,
                                         data.batch, data.queryRows, data.kvRows, data.scale, sinks, dflyKv, data.rowBytes);
        } else {
            qsfa_a5_bsnd::Run<true, true, qsfa_a5_bsnd::HalfHeads>(
                query, kv, sparseIndices, nullptr, attentionOut, user, data.batch, data.queryRows, data.kvRows,
                data.scale, sinks, dflyKv, data.rowBytes, data.queryHeads);
        }
    } else if (TILING_KEY_IS(1)) {
        qsfa_a5_bsnd::Run<true>(query, kv, sparseIndices, actualSeqLengthsKV, attentionOut, user,
                              data.batch, data.queryRows, data.kvRows, data.scale, sinks);
    } else if (TILING_KEY_IS(0)) {
        qsfa_a5_bsnd::Run<false>(query, kv, sparseIndices, nullptr, attentionOut, user,
                               1, data.queryRows, data.kvRows, data.scale, sinks);
    }
}
