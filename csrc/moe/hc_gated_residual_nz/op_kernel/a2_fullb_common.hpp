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

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <type_traits>
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#include "block_epilogue_hc_v0.hpp"
#include "block_epilogue_hc_v1.hpp"
#include "block_epilogue_hc_v2.hpp"
#include "hc_gated_residual_nz_tiling_data.h"

namespace Catlass::Gemm::Kernel::SmallModelA2 {

constexpr int64_t HC_SYNC_MODE = 2;
constexpr int64_t FLAG_V0 = 0;
constexpr int64_t FLAG_C0_0 = 1;
constexpr int64_t FLAG_C0_1 = 2;
constexpr int64_t FLAG_V1 = 3;
constexpr int64_t FLAG_C1_0 = 4;
constexpr int64_t FLAG_C1_1 = 5;

CATLASS_DEVICE
uint32_t HcSubBlockNum()
{
    uint32_t n = AscendC::GetSubBlockNum();
    return n == 0 ? 1 : n;
}

CATLASS_DEVICE
void HcAivSet(int64_t base)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::CrossCoreSetFlag<HC_SYNC_MODE, PIPE_MTE3>(base);
}

CATLASS_DEVICE
void HcAivWait(int64_t base)
{
    AscendC::CrossCoreWaitFlag<HC_SYNC_MODE, PIPE_V>(base);
}

CATLASS_DEVICE
void HcAicSet(int64_t base)
{
    AscendC::CrossCoreSetFlag<HC_SYNC_MODE, PIPE_FIX>(base);
}

CATLASS_DEVICE
void HcAicWait(int64_t base)
{
    AscendC::CrossCoreWaitFlag<HC_SYNC_MODE, PIPE_MTE1>(base);
}

CATLASS_DEVICE
void HcAivSyncAll()
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
}

CATLASS_DEVICE
void HcAivRowRange(uint32_t actualM, uint32_t rowBytes, uint32_t usedAic, uint32_t& begin, uint32_t& end)
{
    uint32_t total = usedAic * HcSubBlockNum();
    if (total == 0) {
        total = 1;
    }
    uint32_t grain = 1;
    while (((rowBytes * grain) & 31u) != 0u && grain < 32u) {
        grain *= 2u;
    }
    uint32_t groups = (actualM + grain - 1u) / grain;
    uint32_t id = static_cast<uint32_t>(AscendC::GetBlockIdx());
    begin = (groups * id / total) * grain;
    end = (groups * (id + 1u) / total) * grain;
    begin = begin < actualM ? begin : actualM;
    end = end < actualM ? end : actualM;
}

template <class Element, uint32_t C1SwizzleDir, bool SmallN = true, class ArchTag_ = Arch::AtlasA2,
          class Tiling = HcForwardMulSumTilingData>
struct HcA2FullBCommon {
    using ArchTag = ArchTag_;
    static constexpr bool kIsA2 = std::is_same_v<ArchTag, Arch::AtlasA2>;
    static constexpr uint32_t L0B_STAGES_C1 = 2;
    static constexpr bool ENABLE_UNIT_FLAG_C1 = true;
    static constexpr bool kSmallNC0UnitFlag = !kIsA2;
    static constexpr uint32_t L0B_STAGES_C0 = 2u;
    static constexpr bool ENABLE_UNIT_FLAG_C0 = SmallN ? kSmallNC0UnitFlag : false;
    static constexpr uint32_t L1M0 = SmallN ? (kIsA2 ? 32u : HC_C0_L1M_SMALL) : 128;
    static constexpr uint32_t kA2SmallN0 = 64u;
    static constexpr uint32_t L1N0 = SmallN ? (kIsA2 ? kA2SmallN0 : HC_C0_L1N0_SMALL) : (kIsA2 ? 256u : HC_L1N0_LARGE);
    static constexpr uint32_t L1K0 = SmallN ? HC_L1K0_SMALL_F16 : (kIsA2 ? 256u : 128u);
    static constexpr uint32_t L1M1 = (SmallN && kIsA2) ? 128u : (SmallN ? HC_L1M_SMALL : 128);
    static constexpr uint32_t L1N1 = HC_L1N1;
    static constexpr uint32_t L1K1 = kIsA2 ? 320u : HC_C1_L1K_F16;
    static constexpr uint32_t L0K0 = SmallN ? HC_L0K0_SMALL : (kIsA2 ? 64u : 32u);
    static constexpr uint32_t L0K1 = kIsA2 ? 64u : 32u;

    using LayoutTagA = layout::RowMajor;
    // Consume pre-packed FRACTAL_NZ weights directly via contiguous-block MTE2 DataCopy.
    using LayoutTagB = layout::nZ;
    using LayoutTagC = layout::RowMajor;

    using DispatchPolicyC0 = Gemm::MmadPingpong<ArchTag, ENABLE_UNIT_FLAG_C0, false, 1, false, 2, 2, 2, L0B_STAGES_C0>;
    using DispatchPolicyC1 = Gemm::MmadPingpong<ArchTag, ENABLE_UNIT_FLAG_C1, false, 1, true, 2, 2, 2, L0B_STAGES_C1>;
    using DispatchPolicyC1A1 = Gemm::MmadPingpong<ArchTag, ENABLE_UNIT_FLAG_C1, false, 1, true, 1, 2, 2, L0B_STAGES_C1>;

    using L1C0 = tla::Shape<tla::Int<L1M0>, tla::Int<L1N0>, tla::Int<L1K0>>;
    using L0C0 = tla::Shape<tla::Int<L1M0>, tla::Int<L1N0>, tla::Int<L0K0>>;
    using L1C1 = tla::Shape<tla::Int<L1M1>, tla::Int<L1N1>, tla::Int<L1K1>>;
    using L0C1 = tla::Shape<tla::Int<L1M1>, tla::Int<L1N1>, tla::Int<L0K1>>;

    using TileCopyC0Packed =
        Gemm::Tile::PackedTileCopyTla<ArchTag, Element, LayoutTagA, Element, LayoutTagB, Element, LayoutTagC, void>;
    using TileCopyC0 = TileCopyC0Packed;
    using TileCopyC1 = TileCopyC0Packed;
    using BlockMmadC0 =
        Gemm::Block::BlockMmadTla<DispatchPolicyC0, L1C0, L0C0, Element, Element, Element, void, TileCopyC0>;
    using BlockMmadC1 =
        Gemm::Block::BlockMmadTla<DispatchPolicyC1, L1C1, L0C1, Element, Element, Element, void, TileCopyC1>;
    using BlockMmadC1A1 =
        Gemm::Block::BlockMmadTla<DispatchPolicyC1A1, L1C1, L0C1, Element, Element, Element, void, TileCopyC1>;
    using BlockSchedulerC1 = Gemm::Block::GemmIdentityBlockSwizzle<3, C1SwizzleDir>;

    struct Params {
        GM_ADDR ptrX;
        GM_ADDR ptrWDownNz;
        GM_ADDR ptrWUpNz;
        GM_ADDR ptrGamma;
        GM_ADDR ptrPrevOut;
        GM_ADDR ptrPrevInject;
        GM_ADDR ptrMixed;
        GM_ADDR ptrInject;
        GM_ADDR ptrCombinedOut;
        GM_ADDR userWs;
        GM_ADDR tiling;
        uint32_t tilingFromUnpacked;
        Tiling const* tilingUnpacked;
    };

    CATLASS_DEVICE
    HcA2FullBCommon() {}

    template <class Body>
    CATLASS_DEVICE void Execute(Params const& params)
    {
        using namespace AscendC;
        if (params.tilingFromUnpacked == 0 || params.tilingUnpacked == nullptr) {
            return;
        }
        Tiling const* td = params.tilingUnpacked;
        uint32_t usedAic = td->usedAic;
        uint32_t mTask = td->mTask;
        uint32_t taskNum = td->taskNum;
        uint32_t d = td->D;
        uint32_t r = td->R;
        uint32_t hidden = td->H;
        uint32_t channels = td->C;
        uint32_t M = td->M;
        float eps = td->eps;
        bool useCombine = td->useCombine != 0;
        bool hasGamma = td->hasGamma != 0;
        bool fuseCombine = td->fuseCombine != 0;
        bool hasPrevInject = td->hasPrevInject != 0;
        uint32_t szT = td->szT;

        uint32_t nConcat = td->nConcat != 0 ? td->nConcat : (useCombine ? (r + channels) : r);
        uint32_t nWs = td->nWs != 0 ? td->nWs : ((nConcat + 15u) / 16u) * 16u;
        uint32_t wDownNAligned = td->wDownNAligned != 0 ? td->wDownNAligned : nWs;

        uint32_t blockIdx = 0;
        if ASCEND_IS_AIC {
            blockIdx = GetBlockIdx();
        } else {
            blockIdx = GetBlockIdx() / HcSubBlockNum();
        }
        if (blockIdx >= usedAic || M == 0u) {
            return;
        }

        Arch::Resource<ArchTag> resource;

        GM_ADDR ws = params.userWs;
        const int64_t xnSlotBytes = static_cast<int64_t>(mTask) * d * szT;
        const int64_t downSlotBytes = static_cast<int64_t>(mTask) * r * szT;
        const int64_t s0 = static_cast<int64_t>(M) * d * szT;
        const int64_t s1 = static_cast<int64_t>(M) * r * szT;
        const uint32_t gateCols = (useCombine && channels > 0) ? channels : 0u;
        const int64_t c0SlotBytes = static_cast<int64_t>(mTask) * (static_cast<int64_t>(r) + gateCols) *
                                    static_cast<int64_t>(sizeof(Element));
        const int64_t s2 = static_cast<int64_t>(2) * c0SlotBytes;

        GM_ADDR ptrXn = ws;
        GM_ADDR ptrDown = ws + s0;
        GM_ADDR ptrC0Base = ws + s0 + s1;
        uint32_t splitk = td->splitkFactor;
        GM_ADDR ptrPartial = ptrC0Base + s2;
        GM_ADDR ptrUp = ptrPartial + static_cast<int64_t>(2) * mTask * nWs * sizeof(float) * splitk;
        GM_ADDR ptrC0Core = ptrC0Base;

        GlobalTensor<Element> gmXn;
        gmXn.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(ptrXn));
        GlobalTensor<Element> gmDown;
        gmDown.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(ptrDown));
        GlobalTensor<Element> gmWDown;
        gmWDown.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(params.ptrWDownNz));
        GlobalTensor<Element> gmWUp;
        gmWUp.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(params.ptrWUpNz));
        GlobalTensor<Element> gmUp;
        gmUp.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(ptrUp));

        auto layoutXnFull = tla::MakeLayout<Element, LayoutTagA>(M, d);
        auto layoutDownFull = tla::MakeLayout<Element, LayoutTagA>(M, r);
        auto layoutWDown = tla::MakeLayout<Element, LayoutTagB>(d, wDownNAligned);
        auto layoutWUp = tla::MakeLayout<Element, LayoutTagB>(r, d);
        auto tensorXn = tla::MakeTensor(gmXn, layoutXnFull, Arch::PositionGM{});
        auto tensorDown = tla::MakeTensor(gmDown, layoutDownFull, Arch::PositionGM{});
        auto tensorWDown = tla::MakeTensor(gmWDown, layoutWDown, Arch::PositionGM{});
        auto tensorWUp = tla::MakeTensor(gmWUp, layoutWUp, Arch::PositionGM{});
        auto layoutUpFull = tla::MakeLayout<Element, LayoutTagC>(M, d);
        auto tensorUp = tla::MakeTensor(gmUp, layoutUpFull, Arch::PositionGM{});

        uint32_t localTasks = taskNum;

        Epilogue::BlockEpilogueHcV0<Element> blockV0;
        Epilogue::BlockEpilogueHcV2<Element> blockV2;
        blockV0.Init(params.ptrX, ptrXn, hasGamma ? params.ptrGamma : nullptr, nullptr, false, false);
        if (fuseCombine) {
            blockV0.InitCombine(params.ptrPrevOut, params.ptrPrevInject, params.ptrCombinedOut, hasPrevInject);
        }
        blockV2.Init(ptrUp, ptrXn, params.ptrMixed, false, false);

        const uint32_t nSliceC1 = (d + L1N1 - 1) / L1N1;

        struct ExecutionContext {
            decltype(splitk)& f_splitk;
            decltype(ptrPartial)& f_ptrPartial;
            decltype(params)& f_params;
            decltype(usedAic)& f_usedAic;
            decltype(mTask)& f_mTask;
            decltype(d)& f_d;
            decltype(r)& f_r;
            decltype(hidden)& f_hidden;
            decltype(channels)& f_channels;
            decltype(M)& f_M;
            decltype(eps)& f_eps;
            decltype(useCombine)& f_useCombine;
            decltype(fuseCombine)& f_fuseCombine;
            decltype(szT)& f_szT;
            decltype(nConcat)& f_nConcat;
            decltype(nWs)& f_nWs;
            decltype(blockIdx)& f_blockIdx;
            decltype(resource)& f_resource;
            decltype(xnSlotBytes)& f_xnSlotBytes;
            decltype(downSlotBytes)& f_downSlotBytes;
            decltype(c0SlotBytes)& f_c0SlotBytes;
            decltype(ptrXn)& f_ptrXn;
            decltype(ptrDown)& f_ptrDown;
            decltype(ptrC0Core)& f_ptrC0Core;
            decltype(tensorXn)& f_tensorXn;
            decltype(tensorDown)& f_tensorDown;
            decltype(tensorWDown)& f_tensorWDown;
            decltype(tensorWUp)& f_tensorWUp;
            decltype(tensorUp)& f_tensorUp;
            decltype(localTasks)& f_localTasks;
            decltype(blockV0)& f_blockV0;
            decltype(blockV2)& f_blockV2;
            decltype(nSliceC1)& f_nSliceC1;
        };
        ExecutionContext context{splitk,   ptrPartial, params,   usedAic,     mTask,         d,           r,
                                 hidden,   channels,   M,        eps,         useCombine,    fuseCombine, szT,
                                 nConcat,  nWs,        blockIdx, resource,    xnSlotBytes,   downSlotBytes,
                                 c0SlotBytes, ptrXn,   ptrDown,  ptrC0Core,   tensorXn,      tensorDown,  tensorWDown,
                                 tensorWUp, tensorUp,  localTasks, blockV0,   blockV2,       nSliceC1};
        Body body;
        body.RunBody(context);
    }
};

} // namespace Catlass::Gemm::Kernel::SmallModelA2
