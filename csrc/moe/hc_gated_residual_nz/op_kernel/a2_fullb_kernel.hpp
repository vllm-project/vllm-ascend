/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "a2_fullb_common.hpp"
#include "a2_fullb_c0_as2.hpp"
#include "a2_fullb_reduce_v1.hpp"
#include "a2_fullb_c1.hpp"

namespace Catlass::Gemm::Kernel::SmallModelA2 {

template <class Element, uint32_t C1SwizzleDir, class ArchTag_ = Arch::AtlasA2,
          class Tiling = HcForwardMulSumTilingData, bool TwoWaves = false, bool Direct128 = false>
struct HcForwardSmallFullBKernel : HcA2FullBCommon<Element, C1SwizzleDir, true, ArchTag_, Tiling> {
    static constexpr bool PreloadSmall = true;
    using Base = HcA2FullBCommon<Element, C1SwizzleDir, true, ArchTag_, Tiling>;
    using Params = typename Base::Params;
    using ArchTag = typename Base::ArchTag;
    using LayoutTagC = typename Base::LayoutTagC;
    using Base::L1M1;
    using Base::L1N1;

    static constexpr int64_t FLAG_V0_SECOND = 7;
    static constexpr int64_t FLAG_V1_SECOND = 6;

    template <class Mmad, class TensorA, class TensorB, class TensorC>
    CATLASS_DEVICE void RunSmallNCubesC1(Mmad& mmad, TensorA const& tensorA, TensorB const& tensorB,
                                         TensorC const& tensorC, uint32_t row, uint32_t actualM, uint32_t nOff,
                                         uint32_t actualN, uint32_t kDim)
    {
        auto tileB = GetTile(tensorB, tla::MakeCoord(0, nOff), tla::MakeShape(kDim, actualN));
        for (uint32_t mOff = 0; mOff < actualM; mOff += L1M1) {
            uint32_t tileM = actualM - mOff < L1M1 ? actualM - mOff : L1M1;
            auto tileA = GetTile(tensorA, tla::MakeCoord(row + mOff, 0), tla::MakeShape(tileM, kDim));
            auto tileC = GetTile(tensorC, tla::MakeCoord(row + mOff, nOff), tla::MakeShape(tileM, actualN));
            mmad(tileA, tileB, tileC, GemmCoord{tileM, actualN, kDim});
        }
    }

    template <class Context>
    CATLASS_DEVICE void RunPreloadedC0(Context& c, uint32_t row, uint32_t rows, uint32_t slot)
    {
        using Policy = std::conditional_t<Direct128, Gemm::MmadTgrA2FullB<ArchTag, false, false, 1, false, 1, 1, 2, 2>,
                                          Gemm::MmadTgrA2SmallB<ArchTag, false, false, 1, false, 2, 1, 2, 2>>;
        static constexpr uint32_t TileM = Direct128 ? 128u : 64u;
        using L1 = tla::Shape<tla::Int<TileM>, tla::Int<160>, tla::Int<512>>;
        using L0 = tla::Shape<tla::Int<TileM>, tla::Int<160>, tla::Int<64>>;
        using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, typename Base::LayoutTagA, Element,
                                                   typename Base::LayoutTagB, float, LayoutTagC, void>;
        using Mmad = Gemm::Block::BlockMmadA2FullBTla<Policy, L1, L0, Element, Element, float, void, Copy>;
        const uint32_t tasks = c.f_splitk * ((c.f_r + 159u) / 160u);
        for (uint32_t task = c.f_blockIdx; task < tasks; task += c.f_usedAic) {
            Mmad block(c.f_resource);
            const uint32_t k = task / 2, n = task % 2;
            const uint32_t ko = k * 1024, no = n * 160;
            auto b = GetTile(c.f_tensorWDown, tla::MakeCoord(ko, no), tla::MakeShape(1024u, 160u));
            // Gate fractal sits at column offset r (= 320, fractal-aligned) inside merged FRACTAL_NZ w_down_nz.
            auto bg = GetTile(c.f_tensorWDown, tla::MakeCoord(ko, c.f_r), tla::MakeShape(1024u, 16u));
            block.PreloadB(b);
            if (c.f_useCombine && n == 0) {
                block.PreloadGate(bg);
            }

            if (task == c.f_blockIdx) {
                HcAicWait(TwoWaves && ((row / c.f_mTask) & 1u) != 0u ? FLAG_V0_SECOND : FLAG_V0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
            }

            auto a = GetTile(c.f_tensorXn, tla::MakeCoord(row, ko), tla::MakeShape(rows, 1024u));
            const int64_t region = static_cast<int64_t>(c.f_mTask) * c.f_nWs * 10;
            auto ptr = reinterpret_cast<__gm__ float*>(c.f_ptrPartial) + slot * region;
            AscendC::GlobalTensor<float> gd, gg;
            gd.SetGlobalBuffer(ptr + static_cast<int64_t>(k) * rows * c.f_r);
            gg.SetGlobalBuffer(ptr + static_cast<int64_t>(10) * rows * c.f_r +
                               static_cast<int64_t>(k) * c.f_mTask * c.f_channels);
            auto td = tla::MakeTensor(gd, tla::MakeLayout<float, LayoutTagC>(rows, c.f_r), Arch::PositionGM{});
            auto tg = tla::MakeTensor(gg, tla::MakeLayout<float, LayoutTagC>(rows, c.f_channels), Arch::PositionGM{});
            auto out = GetTile(td, tla::MakeCoord(0, no), tla::MakeShape(rows, 160u));
            block(a, b, out, GemmCoord{rows, 160u, 1024u});
            if (c.f_useCombine && n == 0) {
                block.SelectGate(true);
                block(a, bg, tg, GemmCoord{rows, c.f_channels, 1024u});
            }
        }
        if (c.f_blockIdx >= tasks) {
            HcAicWait(TwoWaves && ((row / c.f_mTask) & 1u) != 0u ? FLAG_V0_SECOND : FLAG_V0);
        }
    }

    template <class C>
    CATLASS_DEVICE void RunC1FullResident(C& c, uint32_t rows, uint32_t waves, uint32_t firstWave = 0u)
    {
        using C1 =
            Gemm::Block::BlockMmadC1A2FullBTla<typename Base::DispatchPolicyC1A1, typename Base::L1C1,
                                               typename Base::L0C1, Element, Element, Element, void,
                                               typename Base::TileCopyC1, typename Base::BlockMmadC1A1::TileMmad>;
        for (uint32_t w = 0; w < waves; ++w) {
            const uint32_t wave = firstWave + w;
            for (uint32_t n = c.f_blockIdx; n < c.f_nSliceC1; n += 2u * c.f_usedAic) {
                C1 block(c.f_resource);
                const uint32_t next = n + c.f_usedAic;
                auto b0 = GetTile(c.f_tensorWUp, tla::MakeCoord(0, n * L1N1), tla::MakeShape(c.f_r, L1N1));
                block.PreloadSlot(b0, 0u);
                if (next < c.f_nSliceC1) {
                    auto b1 = GetTile(c.f_tensorWUp, tla::MakeCoord(0, next * L1N1), tla::MakeShape(c.f_r, L1N1));
                    block.PreloadSlot(b1, 1u);
                }
                if (n == c.f_blockIdx) {
                    HcAicWait(TwoWaves && (wave & 1u) != 0u ? FLAG_V1_SECOND : FLAG_V1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                }
                block.BeginWave();
                for (uint32_t slot = 0; slot < 2u && n + slot * c.f_usedAic < c.f_nSliceC1; ++slot) {
                    block.SelectB(slot);
                    const uint32_t off = (n + slot * c.f_usedAic) * L1N1;
                    RunSmallNCubesC1(block, c.f_tensorDown, c.f_tensorWUp, c.f_tensorUp, wave * c.f_mTask, rows, off,
                                     L1N1, c.f_r);
                }
            }
            if (c.f_blockIdx >= c.f_nSliceC1) {
                HcAicWait(TwoWaves && (wave & 1u) != 0u ? FLAG_V1_SECOND : FLAG_V1);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            HcAicSet((wave & 1u) == 0u ? FLAG_C1_0 : FLAG_C1_1);
        }
    }

    template <class Context>
    CATLASS_DEVICE void RunBody(Context& c)
    {
        using namespace AscendC;
        auto& params = c.f_params;
        auto& usedAic = c.f_usedAic;
        auto& mTask = c.f_mTask;
        auto& d = c.f_d;
        auto& r = c.f_r;
        auto& hidden = c.f_hidden;
        auto& channels = c.f_channels;
        auto& M = c.f_M;
        auto& eps = c.f_eps;
        auto& useCombine = c.f_useCombine;
        auto& fuseCombine = c.f_fuseCombine;
        auto& szT = c.f_szT;
        auto& nWs = c.f_nWs;
        auto& resource = c.f_resource;
        auto& localTasks = c.f_localTasks;
        auto& blockV0 = c.f_blockV0;
        auto& blockV2 = c.f_blockV2;

        for (uint32_t wave = 0; wave <= localTasks + 1; ++wave) {
            if (wave < localTasks) {
                uint32_t row = wave * mTask;
                uint32_t actualM = M - row < mTask ? M - row : mTask;
                uint32_t slot = wave & 1;
                if ASCEND_IS_AIV {
                    const uint32_t totalAiv = usedAic * HcSubBlockNum();
                    blockV0.RunChannelRange(resource, row, actualM, totalAiv, d, channels, hidden, eps, fuseCombine);
                    HcAivSyncAll();
                    if constexpr (TwoWaves) {
                        HcAivSet((wave & 1u) == 0u ? FLAG_V0 : FLAG_V0_SECOND);
                    } else {
                        HcAivSet(FLAG_V0);
                    }
                }
                if ASCEND_IS_AIC {
                    RunPreloadedC0(c, row, actualM, slot);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    HcAicSet(slot == 0 ? FLAG_C0_0 : FLAG_C0_1);
                }
            }
            if (wave >= 1 && (wave - 1) < localTasks) {
                uint32_t prev = wave - 1;
                uint32_t prevSlot = prev & 1;
                uint32_t row = prev * mTask;
                uint32_t actualM = M - row < mTask ? M - row : mTask;
                if ASCEND_IS_AIV {
                    HcAivWait(prevSlot == 0 ? FLAG_C0_0 : FLAG_C0_1);
                    HcAivSyncAll();
                    const int64_t region = static_cast<int64_t>(mTask) * nWs * 10 * sizeof(float);
                    Epilogue::SmallModelA2::BlockHcReduceV1<Element>{}(
                        resource, c.f_ptrPartial + prevSlot * region,
                        c.f_ptrDown + static_cast<int64_t>(row) * r * sizeof(Element),
                        params.ptrInject + static_cast<int64_t>(row) * channels * sizeof(Element), actualM, r, channels,
                        useCombine, mTask * channels, nullptr);
                    HcAivSyncAll();
                    if constexpr (TwoWaves) {
                        HcAivSet(prevSlot == 0u ? FLAG_V1 : FLAG_V1_SECOND);
                    } else {
                        HcAivSet(FLAG_V1);
                    }
                }
                if ASCEND_IS_AIC {
                    RunC1FullResident(c, actualM, 1u, prev);
                }
            }
            if (wave >= 2 && (wave - 2) < localTasks) {
                uint32_t prev2 = wave - 2;
                uint32_t c1Slot = prev2 & 1;
                uint32_t row = prev2 * mTask;
                uint32_t actualM = M - row < mTask ? M - row : mTask;
                if ASCEND_IS_AIV {
                    HcAivWait(c1Slot == 0 ? FLAG_C1_0 : FLAG_C1_1);
                    HcAivSyncAll();
                    const uint32_t totalAiv = usedAic * HcSubBlockNum();
                    blockV2.RunTiledAllAiv(resource, row, actualM, totalAiv, channels, hidden);
                }
            }
        }
    }

    CATLASS_DEVICE void operator()(Params const& params)
    {
        Base::template Execute<HcForwardSmallFullBKernel>(params);
    }
};

} // namespace Catlass::Gemm::Kernel::SmallModelA2
