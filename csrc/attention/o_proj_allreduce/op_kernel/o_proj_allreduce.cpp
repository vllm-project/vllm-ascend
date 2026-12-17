// SPDX-License-Identifier: Apache-2.0
#define O_PROJ_ALLREDUCE_DEVICE
#include "o_proj_allreduce.h"

template <bool Dynamic, bool Prepared>
__aicore__ inline void RunOProj(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias,
                                GM_ADDR out, GM_ADDR base, uint32_t m, uint32_t n, uint32_t k, uint32_t rank,
                                uint32_t rounds, uint32_t tileBytes)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        uint32_t tile = OProj::kHeaderBytes + AscendC::GetBlockIdx() * tileBytes;
        OProj::Project<Prepared>(pipe, x, weight, base + tile, m, k);
    }
    if ASCEND_IS_AIV {
        uint32_t tile = OProj::kHeaderBytes + (AscendC::GetBlockIdx() / OProj::kLanes) * tileBytes;
        OProj::Vector<Dynamic, Prepared>(pipe, x, scale, offset, deq, bias, out, base, tile, m, n, k, rank, rounds);
    }
}

// CANN 9.2.1 needs concrete entry points to generate aclrtlaunch_*.
// Suffixes pair dynamic/per-tensor quantization with direct/prepared input.
extern "C" __global__ __aicore__ void o_proj_allreduce_kernel_dd(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias, GM_ADDR out, GM_ADDR workspace,
    uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t rounds, uint32_t tileBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunOProj<true, false>(x, weight, scale, offset, deq, bias, out, workspace, m, n, k, rank, rounds, tileBytes);
}

extern "C" __global__ __aicore__ void o_proj_allreduce_kernel_dp(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias, GM_ADDR out, GM_ADDR workspace,
    uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t rounds, uint32_t tileBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunOProj<true, true>(x, weight, scale, offset, deq, bias, out, workspace, m, n, k, rank, rounds, tileBytes);
}

extern "C" __global__ __aicore__ void o_proj_allreduce_kernel_pd(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias, GM_ADDR out, GM_ADDR workspace,
    uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t rounds, uint32_t tileBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunOProj<false, false>(x, weight, scale, offset, deq, bias, out, workspace, m, n, k, rank, rounds, tileBytes);
}

extern "C" __global__ __aicore__ void o_proj_allreduce_kernel_pp(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias, GM_ADDR out, GM_ADDR workspace,
    uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t rounds, uint32_t tileBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunOProj<false, true>(x, weight, scale, offset, deq, bias, out, workspace, m, n, k, rank, rounds, tileBytes);
}

extern "C" void launch_o_proj_allreduce(void *stream, void *x, void *weight, void *scale, void *offset,
                                      void *deq_scale, void *quant_bias, void *out, void *workspace,
                                      uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t world,
                                      bool dynamic, bool prepared)
{
    const uint32_t blocks = n / OProj::kTileN;
    const uint32_t rounds = OProj::Rounds(world);
    const uint32_t tileBytes = OProj::TileBytes(world);
#define O_PROJ_ARGS                                                                                              \
    static_cast<uint8_t *>(x), static_cast<uint8_t *>(weight), static_cast<uint8_t *>(scale),                    \
        static_cast<uint8_t *>(offset), static_cast<uint8_t *>(deq_scale), static_cast<uint8_t *>(quant_bias),   \
        static_cast<uint8_t *>(out), static_cast<uint8_t *>(workspace), m, n, k, rank, rounds, tileBytes

    if (dynamic && prepared) {
        o_proj_allreduce_kernel_dp<<<blocks, nullptr, stream>>>(O_PROJ_ARGS);
    } else if (dynamic) {
        o_proj_allreduce_kernel_dd<<<blocks, nullptr, stream>>>(O_PROJ_ARGS);
    } else if (prepared) {
        o_proj_allreduce_kernel_pp<<<blocks, nullptr, stream>>>(O_PROJ_ARGS);
    } else {
        o_proj_allreduce_kernel_pd<<<blocks, nullptr, stream>>>(O_PROJ_ARGS);
    }
#undef O_PROJ_ARGS
}
