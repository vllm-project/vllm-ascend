// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#if __has_include("../../hisparse_resolve_residency/op_kernel/resolver_launch.h")
#include "../../hisparse_resolve_residency/op_kernel/resolver_launch.h"
#else
#include "../hisparse_resolve_residency/resolver_launch.h"
#endif

extern "C" __global__ __aicore__ void hisparse_resolve_residency_c8(
    GM_ADDR logical,
    GM_ADDR hot_table,
    GM_ADDR requests,
    GM_ADDR states,
    GM_ADDR source,
    GM_ADDR resident,
    GM_ADDR valid_rows,
    GM_ADDR tags,
    GM_ADDR lru,
    GM_ADDR physical,
    GM_ADDR resolved,
    GM_ADDR errors,
    GM_ADDR attention,
    GM_ADDR counts,
    GM_ADDR swap_host,
    GM_ADDR swap_device,
    GM_ADDR swap_counts,
    GM_ADDR miss_mask,
    GM_ADDR stats,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    launch_resolver<true>(tilingData, logical, hot_table, requests, states, source, resident, valid_rows,
                           tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device,
                           swap_counts, miss_mask, stats);
}
