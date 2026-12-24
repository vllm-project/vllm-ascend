// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "kernel_operator.h"

using namespace AscendC;

namespace {
// Ascend950/Arch35 GetSystemCycle advances at 1000 ticks per microsecond.
// The 50-tick conversion used by C220 makes an 800-us delay last about 40 us.
constexpr int64_t kSystemCyclesPerUs = 1000;
}

extern "C" __global__ __aicore__ void a5_aiv_delay(
    GM_ADDR ticket, GM_ADDR ticketOut, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)ticket;
    (void)ticketOut;
    (void)workspace;
    if (g_coreType == AIC) return;
    GET_TILING_DATA(data, tiling);
    if (TILING_KEY_IS(1)) {
        const int64_t begin = GetSystemCycle();
        const int64_t cycles = data.delayUs * kSystemCyclesPerUs;
        while (GetSystemCycle() - begin < cycles) {}
    }
}
