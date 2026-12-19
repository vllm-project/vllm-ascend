#pragma once

// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// GMM1 for the selected range of experts.
#include <cstdint>
#include <cstring>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "home_gmm_tiling.h"

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#include "arch35/weight_quant_basic_block/basic_block_config.h"
#include "arch35/weight_quant_basic_block/weight_quant_basic_block.h"
#include "grouped_matmul_utils.h"
#include "home_gmm_mx_controller.h"
#endif

namespace {
constexpr uint32_t kMxGroupSize = 32;
constexpr uint32_t kMxBaseM = 128;
constexpr uint32_t kMxBaseN = 128;
constexpr uint32_t kMxBaseK = 256;
constexpr uint32_t kBfBaseM = 128;
constexpr uint32_t kBfBaseN = 128;
constexpr uint32_t kCubeAlignment = 16;

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
static constexpr WeightQuantBatchMatmulV2::Arch35::VecAntiQuantConfig kMxVectorConfig{4, 0};
#endif

__aicore__ inline void home_gmm_mxfp4_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR w_scale,
                          GM_ADDR x_scale, GM_ADDR counts, GM_ADDR out,
                          RangeArgs args) {
#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
    AscendC::TPipe pipe;
    GroupedMatmulTilingData::GMMWeightQuantParam base{};
    base.groupNum = args.groups;
    base.coreNum = args.cores;
    base.kSize = args.k;
    base.nSize = args.n;
    base.singleX = base.singleWeight = base.singleY = 1;
    base.groupType = 0;
    base.groupListType = 1;
    base.groupSize = kMxGroupSize;
    base.mainBlockSize = kMxBaseN;
    base.mainBlockCount = args.n / kMxBaseN;

    TCubeTiling mm{};
    mm.baseM = kMxBaseM;
    mm.baseN = kMxBaseN;
    mm.baseK = kMxBaseK;
    mm.stepKa = 1;
    mm.stepKb = 1;
    mm.isBias = 0;

    using namespace WeightQuantBatchMatmulV2::Arch35;
    GROUPED_MATMUL::MoonepHomeGmmMxController<
        fp8_e4m3fn_t, fp4x2_e2m1_t, fp8_e8m0_t, uint64_t, fp8_e8m0_t,
        float, bfloat16_t, WeightQuantMatmulBasicBlock,
        MXA8W4_NZNK, kMxVectorConfig, false> op;
    op.Init(x, w, nullptr, w_scale, nullptr, nullptr, counts, x_scale, out,
            &base, &mm, nullptr, &pipe, args.begin, args.end);
    op.Process();
#endif
}

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
template <CubeFormat Format, bool Transpose>
class Bf16RangeKernel {
    using A = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using B = AscendC::MatmulType<AscendC::TPosition::GM, Format, bfloat16_t, Transpose>;
    using C = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using Bias = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
    matmul::MatmulImpl<A, B, C, Bias> mm_;
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR counts, GM_ADDR out,
                              RangeArgs args, Bf16Plan plan) {
        AscendC::TPipe pipe;
        AscendC::GlobalTensor<bfloat16_t> x_gm, w_gm, out_gm;
        AscendC::GlobalTensor<int64_t> groups;
        x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w));
        out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
        groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(counts));
        mm_.Init(&plan.tiling, &pipe);
        uint64_t row_base = 0;
        uint64_t block_base = 0;
        for (uint32_t expert = 0; expert < args.groups; ++expert) {
            const uint64_t rows = static_cast<uint64_t>(groups.GetValue(expert));
            if (expert >= args.begin && expert < args.end && rows != 0) {
                const uint64_t m_blocks = (rows + kBfBaseM - 1) / kBfBaseM;
                const uint64_t n_blocks = (args.n + kBfBaseN - 1) / kBfBaseN;
                const uint64_t tasks = m_blocks * n_blocks;
                uint64_t task = GetBlockIdx() >= block_base ? GetBlockIdx() : GetBlockIdx() + args.cores;
                for (; task < block_base + tasks; task += args.cores) {
                    const uint64_t local = task - block_base;
                    const uint64_t m_offset = (local / n_blocks) * kBfBaseM;
                    const uint64_t n_offset = (local % n_blocks) * kBfBaseN;
                    const uint64_t tile_m = (rows - m_offset < kBfBaseM ? rows - m_offset : kBfBaseM);
                    const uint64_t tile_n = (args.n - n_offset < kBfBaseN ? args.n - n_offset : kBfBaseN);
                    uint64_t weight_offset;
                    if constexpr (Format == CubeFormat::NZ) {
                        weight_offset = Transpose ? n_offset * kCubeAlignment : n_offset * args.k;
                    } else {
                        weight_offset = Transpose ? n_offset * args.k : n_offset;
                    }
                    mm_.SetOrgShape(rows, args.n, args.k);
                    mm_.SetSingleShape(tile_m, tile_n, args.k);
                    mm_.SetTensorA(x_gm[(row_base + m_offset) * args.k], false);
                    mm_.SetTensorB(w_gm[expert * args.k * args.n + weight_offset], Transpose);
                    mm_.template IterateAll<false>(out_gm[(row_base + m_offset) * args.n + n_offset], 0);
                }
                block_base = (block_base + tasks) % args.cores;
            }
            row_base += rows;
        }
        mm_.End();
    }
};

#endif

template <CubeFormat Format, bool Transpose>
__aicore__ inline void home_gmm_bf16_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR counts, GM_ADDR out,
                         RangeArgs args, Bf16Plan plan) {
#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
    Bf16RangeKernel<Format, Transpose> kernel;
    kernel.Run(x, w, counts, out, args, plan);
#endif
}

}  // namespace
