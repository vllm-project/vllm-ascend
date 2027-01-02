// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu.cpp
 * \brief Kernel entry for the fused Matmul(gate_up) + SwiGLU op (Ascend 950, MIX_AIC_1_2).
 *
 * NOTE: KERNEL_TASK_TYPE_DEFAULT / REGISTER_TILING_DEFAULT must stay OUTSIDE any
 * __NPU_ARCH__ guard — the AscendC feature-precompile pass that extracts the tiling
 * struct does not run with __NPU_ARCH__==3510 and would miss them. The kernel BODY
 * (raw arch35 Mmad/Fixpipe) goes inside the guard.
 */

#include "matmul_swiglu.h"

using namespace kernels;

extern "C" __global__ __aicore__ void matmul_swiglu(GM_ADDR x, GM_ADDR weight, GM_ADDR y,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MatmulSwigluTilingData);
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
    GET_TILING_DATA(tilingData, tiling);
    AscendC::InitSocState();

    KernelMmadSwiglu<DTYPE_X> op;
    op.Init(x, weight, y, &tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}
