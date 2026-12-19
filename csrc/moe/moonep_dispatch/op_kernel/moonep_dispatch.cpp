// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "moonep_dispatch_tiling.h"

#if ORIG_DTYPE_DST == DT_UINT8
#include "moonep_dispatch_udma_impl.h"
#else
#include "moonep_dispatch_impl.h"
#endif

extern "C" __global__ __aicore__ void moonep_dispatch(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR row_bound, GM_ADDR weights,
    GM_ADDR dst, GM_ADDR dup_groups, GM_ADDR dup_loffs, GM_ADDR dup_counts,
    GM_ADDR output, GM_ADDR output_scales, GM_ADDR packed_input,
    GM_ADDR hidden_buf, GM_ADDR weights_buf, GM_ADDR sync_buffer, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchTiling, params, tiling);
    (void)workspace;
#if ORIG_DTYPE_INPUT == DT_FLOAT8_E4M3FN
#if ORIG_DTYPE_DST == DT_UINT8
    moonep_dispatch_mxfp8_udma_kernel(
        input, input_scales, output, output_scales, row_bound, packed_input,
        weights, dst, dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf,
        sync_buffer, params.config, params.magic);
#else
    moonep_dispatch_mxfp8_mte_kernel(
        input, input_scales, output, output_scales, row_bound,
        weights, dst, dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf, params.config);
#endif
#else
#if ORIG_DTYPE_DST == DT_UINT8
    moonep_dispatch_udma_kernel(
        input, weights, dst, dup_groups, dup_loffs, dup_counts,
        hidden_buf, weights_buf, sync_buffer, params.config, params.magic);
#else
    moonep_dispatch_kernel(
        input, weights, dst, dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf, params.config);
#endif
#endif
}
