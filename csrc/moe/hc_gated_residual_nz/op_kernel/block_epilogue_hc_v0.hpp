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

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "hc_gm_copy.hpp"

namespace Catlass::Epilogue {

struct EpilogueHcV0Rms {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = 1;
};

template <class Element, class ArchTag = Arch::AtlasA2>
class BlockEpilogueHcV0 {
public:
    using ElementCompute = float;
    static constexpr uint32_t TMP_ELEMS = 512;

    CATLASS_DEVICE
    BlockEpilogueHcV0() {}

    CATLASS_DEVICE
    void Init(GM_ADDR gmX, GM_ADDR gmXn, GM_ADDR gmGamma, GM_ADDR gmInvRms, bool l2HintX, bool l2HintXn)
    {
        using namespace AscendC;
        gX_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(gmX));
        if (l2HintX) {
            gX_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        gXn_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(gmXn));
        if (l2HintXn) {
            gXn_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        hasGamma_ = gmGamma != nullptr;
        if (hasGamma_) {
            gGamma_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gmGamma));
        }
        hasInv_ = gmInvRms != nullptr;
        if (hasInv_) {
            gInvRms_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gmInvRms));
        }
    }

    CATLASS_DEVICE
    void InitCombine(GM_ADDR gmPrevOut, GM_ADDR gmPrevInject, GM_ADDR gmCombinedOut, bool hasPrevInject)
    {
        hasCombine_ = (gmPrevOut != nullptr && gmCombinedOut != nullptr);
        hasPrevInject_ = hasCombine_ && hasPrevInject && (gmPrevInject != nullptr);
        if (hasCombine_) {
            gPrevOut_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(gmPrevOut));
            gCombinedOut_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(gmCombinedOut));
            if (hasPrevInject_) {
                gPrevInject_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(gmPrevInject));
            }
        }
    }

    // Sub-row (row, channel) parallel CombineFinal + per-branch GemmaRMSNorm across all active AIVs.
    template <class Resource>
    CATLASS_DEVICE void RunChannelRange(Resource& resource, uint32_t baseRow, uint32_t actualM, uint32_t totalAiv,
                                        uint32_t d, uint32_t channels, uint32_t hidden, float eps, bool fuseCombine)
    {
        using namespace AscendC;
        if (actualM == 0 || channels == 0 || hidden == 0 || totalAiv == 0) {
            return;
        }
        const uint32_t aivId = static_cast<uint32_t>(GetBlockIdx());
        if (aivId >= totalAiv) {
            return;
        }
        const uint32_t totalMc = actualM * channels;
        const uint32_t mcBegin = (totalMc * aivId) / totalAiv;
        const uint32_t mcEnd = (totalMc * (aivId + 1u)) / totalAiv;
        const uint32_t numMc = mcEnd > mcBegin ? (mcEnd - mcBegin) : 0u;
        if (numMc == 0u) {
            return;
        }

        auto align32 = [](uint32_t n) { return (n + 31u) & ~31u; };
        const uint32_t colBytesT = align32(hidden * static_cast<uint32_t>(sizeof(Element)));
        const uint32_t colBytesF = align32(hidden * static_cast<uint32_t>(sizeof(float)));

        uint32_t off = 0;
        LocalTensor<uint8_t> ub = resource.ubBuf.template GetBufferByByte<uint8_t>(0);
        LocalTensor<Element> inX0 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> inX1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> inPrev0 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> inPrev1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> outComb0 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> outComb1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> outXn0 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> outXn1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;

        LocalTensor<float> ubXFp32 = ub[off].template ReinterpretCast<float>();
        off += colBytesF;
        LocalTensor<float> ubPrevFp32 = ub[off].template ReinterpretCast<float>();
        off += colBytesF;
        LocalTensor<float> ubRowF = ub[off].template ReinterpretCast<float>();
        off += colBytesF;

        LocalTensor<float> ubTmp = ub[off].template ReinterpretCast<float>();
        off += 64u * sizeof(float);
        LocalTensor<float> ubOnes = ub[off].template ReinterpretCast<float>();
        off += 32u;
        LocalTensor<float> ubBrc = ub[off].template ReinterpretCast<float>();
        off += 8u * 32u;

        LocalTensor<Element> ubInjBf16 = ub[off].template ReinterpretCast<Element>();
        off += 1024u;
        LocalTensor<float> ubInjFp32 = ub[off].template ReinterpretCast<float>();
        off += 2048u;

        LocalTensor<float> ubGamma = ub[off].template ReinterpretCast<float>();
        const uint32_t gammaAllBytes = align32(channels * hidden * static_cast<uint32_t>(sizeof(float)));
        off += gammaAllBytes;
        (void)off;

        Duplicate(ubOnes, 1.0f, 8);
        PipeBarrier<PIPE_V>();

        if (hasGamma_) {
            if (numMc >= channels) {
                DataCopy(ubGamma, gGamma_, channels * hidden);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                Adds(ubGamma, ubGamma, 1.0f, channels * hidden);
                PipeBarrier<PIPE_V>();
            } else {
                uint32_t chanMask = 0u;
                for (uint32_t mc = mcBegin; mc < mcEnd; ++mc) {
                    chanMask |= (1u << (mc % channels));
                }
                for (uint32_t c = 0; c < channels; ++c) {
                    if ((chanMask & (1u << c)) != 0u) {
                        DataCopy(ubGamma[c * hidden], gGamma_[c * hidden], hidden);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                for (uint32_t c = 0; c < channels; ++c) {
                    if ((chanMask & (1u << c)) != 0u) {
                        Adds(ubGamma[c * hidden], ubGamma[c * hidden], 1.0f, hidden);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        }

        const bool doCombine = fuseCombine && hasCombine_;
        uint32_t alignedInjElem = 0;
        if (doCombine && hasPrevInject_) {
            const uint32_t firstElem = baseRow * channels + mcBegin;
            alignedInjElem = firstElem & ~15u;
            const uint32_t endElem = baseRow * channels + mcEnd;
            const uint32_t copyElems = endElem - alignedInjElem;
            DataCopyExtParams injCp{1, copyElems * static_cast<uint32_t>(sizeof(Element)), 0, 0, 0};
            DataCopyPadExtParams<Element> injPad{false, 0, 0, static_cast<Element>(0)};
            DataCopyPad(ubInjBf16, gPrevInject_[alignedInjElem], injCp, injPad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            const uint32_t castElems = (copyElems + 15u) & ~15u;
            Cast(ubInjFp32, ubInjBf16, RoundMode::CAST_NONE, castElems);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
        }

        constexpr int32_t kRep = 64;
        auto powerTwo = [](int32_t n1) {
            n1 |= n1 >> 1;
            n1 |= n1 >> 2;
            n1 |= n1 >> 4;
            n1 |= n1 >> 8;
            n1 |= n1 >> 16;
            return (n1 + 1) >> 1;
        };
        const int32_t count = static_cast<int32_t>(hidden);
        const int32_t body0 = count > kRep ? powerTwo(count) : count;
        const int32_t tail0 = count > kRep ? count - body0 : 0;
        const uint64_t maskCount = count > kRep ? static_cast<uint64_t>(kRep) : static_cast<uint64_t>(count);
        const float invHidden = 1.0f / static_cast<float>(count);
        const BinaryRepeatParams mulBrcParams{1, 1, 0, 8, 8, 0};

        LocalTensor<Element> inXSlot[2] = {inX0, inX1};
        LocalTensor<Element> inPrevSlot[2] = {inPrev0, inPrev1};
        LocalTensor<Element> outCombSlot[2] = {outComb0, outComb1};
        LocalTensor<Element> outXnSlot[2] = {outXn0, outXn1};
        static constexpr event_t kXEv[2] = {EVENT_ID0, EVENT_ID1};
        static constexpr event_t kPrevEv[2] = {EVENT_ID2, EVENT_ID3};
        static constexpr event_t kCombEv[2] = {EVENT_ID2, EVENT_ID3};

        SetFlag<HardEvent::V_MTE2>(kXEv[0]);
        SetFlag<HardEvent::V_MTE2>(kXEv[1]);
        SetFlag<HardEvent::V_MTE2>(kPrevEv[0]);
        SetFlag<HardEvent::V_MTE2>(kPrevEv[1]);
        SetFlag<HardEvent::MTE3_V>(kXEv[0]);
        SetFlag<HardEvent::MTE3_V>(kXEv[1]);
        SetFlag<HardEvent::MTE3_V>(kCombEv[0]);
        SetFlag<HardEvent::MTE3_V>(kCombEv[1]);

        const uint32_t firstRow = baseRow + (mcBegin / channels);
        const uint32_t firstC = mcBegin % channels;
        const uint32_t lastRow = baseRow + ((mcEnd - 1u) / channels);

        WaitFlag<HardEvent::V_MTE2>(kXEv[0]);
        DataCopy(inXSlot[0], gX_[static_cast<int64_t>(firstRow) * d + static_cast<int64_t>(firstC) * hidden], hidden);
        SetFlag<HardEvent::MTE2_V>(kXEv[0]);

        if (doCombine) {
            WaitFlag<HardEvent::V_MTE2>(kPrevEv[0]);
            DataCopy(inPrevSlot[0], gPrevOut_[static_cast<int64_t>(firstRow) * hidden], hidden);
            SetFlag<HardEvent::MTE2_V>(kPrevEv[0]);
        }

        uint32_t loadedPrevRow = 0xffffffffu;
        uint32_t prevRowStep = 0u;

        for (uint32_t idx = 0; idx < numMc; ++idx) {
            const uint32_t mc = mcBegin + idx;
            const uint32_t slot = idx & 1u;
            const event_t ev = kXEv[slot];
            const event_t combEv = kCombEv[slot];
            const uint32_t globalM = baseRow + (mc / channels);
            const uint32_t c = mc % channels;
            const int64_t outOff = static_cast<int64_t>(globalM) * d + static_cast<int64_t>(c) * hidden;

            if (doCombine && globalM != loadedPrevRow) {
                const uint32_t rSlot = prevRowStep & 1u;
                const event_t rEv = kPrevEv[rSlot];
                WaitFlag<HardEvent::MTE2_V>(rEv);
                if (globalM < lastRow) {
                    const uint32_t nxtRSlot = rSlot ^ 1u;
                    const event_t nxtREv = kPrevEv[nxtRSlot];
                    WaitFlag<HardEvent::V_MTE2>(nxtREv);
                    DataCopy(inPrevSlot[nxtRSlot], gPrevOut_[static_cast<int64_t>(globalM + 1u) * hidden], hidden);
                    SetFlag<HardEvent::MTE2_V>(nxtREv);
                }
                Cast(ubPrevFp32, inPrevSlot[rSlot], RoundMode::CAST_NONE, hidden);
                SetFlag<HardEvent::V_MTE2>(rEv);
                PipeBarrier<PIPE_V>();
                loadedPrevRow = globalM;
                ++prevRowStep;
            }

            WaitFlag<HardEvent::MTE2_V>(ev);
            if (idx + 1u < numMc) {
                const uint32_t nextMc = mc + 1u;
                const uint32_t nextGlobalM = baseRow + (nextMc / channels);
                const uint32_t nextC = nextMc % channels;
                const uint32_t nxtSlot = slot ^ 1u;
                const event_t nxtEv = kXEv[nxtSlot];
                WaitFlag<HardEvent::V_MTE2>(nxtEv);
                DataCopy(inXSlot[nxtSlot],
                         gX_[static_cast<int64_t>(nextGlobalM) * d + static_cast<int64_t>(nextC) * hidden],
                         hidden);
                SetFlag<HardEvent::MTE2_V>(nxtEv);
            }

            Cast(ubXFp32, inXSlot[slot], RoundMode::CAST_NONE, hidden);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();

            if (doCombine) {
                if (hasPrevInject_) {
                    const float injVal = ubInjFp32.GetValue((globalM * channels + c) - alignedInjElem);
                    Muls(ubRowF, ubPrevFp32, injVal, hidden);
                    PipeBarrier<PIPE_V>();
                    Add(ubRowF, ubXFp32, ubRowF, hidden);
                } else {
                    Add(ubRowF, ubXFp32, ubPrevFp32, hidden);
                }
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE3_V>(combEv);
                Cast(outCombSlot[slot], ubRowF, RoundMode::CAST_RINT, hidden);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(combEv);
                WaitFlag<HardEvent::V_MTE3>(combEv);
                DataCopy(gCombinedOut_[outOff], outCombSlot[slot], hidden);
                SetFlag<HardEvent::MTE3_V>(combEv);
                Cast(ubXFp32, outCombSlot[slot], RoundMode::CAST_NONE, hidden);
                PipeBarrier<PIPE_V>();
            }

            Mul(ubRowF, ubXFp32, ubXFp32, hidden);
            PipeBarrier<PIPE_V>();
            if (count > kRep) {
                if (tail0 > 0) {
                    Add(ubRowF, ubRowF, ubRowF[body0], tail0);
                    PipeBarrier<PIPE_V>();
                }
                int32_t body = body0;
                while (body > kRep) {
                    body /= 2;
                    Add(ubRowF, ubRowF, ubRowF[body], body);
                    PipeBarrier<PIPE_V>();
                }
            }
            AscendCUtils::SetMask<float>(maskCount);
            if (g_coreType == AIV) {
                WholeReduceSum<float, false>(ubTmp, ubRowF, static_cast<uint64_t>(kRep), 1, 0, 1, 0);
            }
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();

            Brcb(ubBrc, ubTmp, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            LocalTensor<float> brcBlk = ubBrc[0];
            Muls(brcBlk, brcBlk, invHidden, 8);
            PipeBarrier<PIPE_V>();
            Adds(brcBlk, brcBlk, eps, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(brcBlk, brcBlk, 8);
            PipeBarrier<PIPE_V>();
            Div(brcBlk, ubOnes, brcBlk, 8);
            PipeBarrier<PIPE_V>();

            {
                constexpr uint32_t kCntrMax = 4096;
                uint32_t rowOff = 0;
                do {
                    const uint32_t len = hidden - rowOff < kCntrMax ? hidden - rowOff : kCntrMax;
                    SetMaskCount();
                    SetVectorMask<float, MaskMode::COUNTER>(len);
                    Mul<float, false>(ubRowF[rowOff], ubXFp32[rowOff], brcBlk, MASK_PLACEHOLDER, 1, mulBrcParams);
                    PipeBarrier<PIPE_V>();
                    rowOff += len;
                } while (rowOff < hidden);
                SetMaskNorm();
                ResetMask();
            }

            if (hasGamma_) {
                Mul(ubRowF, ubRowF, ubGamma[c * hidden], hidden);
                PipeBarrier<PIPE_V>();
            }

            WaitFlag<HardEvent::MTE3_V>(ev);
            Cast(outXnSlot[slot], ubRowF, RoundMode::CAST_RINT, hidden);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(gXn_[outOff], outXnSlot[slot], hidden);
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(kXEv[0]);
        WaitFlag<HardEvent::V_MTE2>(kXEv[1]);
        WaitFlag<HardEvent::V_MTE2>(kPrevEv[0]);
        WaitFlag<HardEvent::V_MTE2>(kPrevEv[1]);
        WaitFlag<HardEvent::MTE3_V>(kXEv[0]);
        WaitFlag<HardEvent::MTE3_V>(kXEv[1]);
        WaitFlag<HardEvent::MTE3_V>(kCombEv[0]);
        WaitFlag<HardEvent::MTE3_V>(kCombEv[1]);
        PipeBarrier<PIPE_ALL>();
    }

    template <class Resource>
    CATLASS_DEVICE void operator()(Resource& resource, int64_t offX, int64_t offXn, uint32_t actualM, uint32_t d,
                                   uint32_t channels, uint32_t hidden, float eps, bool useCombine,
                                   bool disableSubSplit = false, int64_t offInv = 0, uint32_t taskRows = 0)
    {
        using namespace AscendC;
        if (actualM == 0) {
            return;
        }
        const uint32_t subNum = GetSubBlockNum() == 0 ? 1 : GetSubBlockNum();
        const uint32_t subIdx = GetSubBlockIdx();
        const uint32_t splitRows = taskRows == 0 ? actualM : taskRows;
        const uint32_t row0 = (splitRows + subNum - 1) / subNum;
        uint32_t rowStart = subIdx * row0;
        uint32_t rowEnd = rowStart + row0 < actualM ? rowStart + row0 : actualM;
        if (disableSubSplit) {
            rowStart = 0;
            rowEnd = actualM;
        }
        (void)useCombine;
        GlobalTensor<Element> gX = gX_[offX];
        GlobalTensor<Element> gXn = gXn_[offXn];
        GlobalTensor<float> gGamma;
        if (hasGamma_) {
            gGamma = gGamma_;
        }
        GlobalTensor<float> gInvRms;
        if (hasInv_) {
            gInvRms = gInvRms_[offInv];
        }

        uint32_t off = 0;
        LocalTensor<uint8_t> ub = resource.ubBuf.template GetBufferByByte<uint8_t>(0);
        auto align32 = [](uint32_t n) { return (n + 31u) & ~31u; };
        uint32_t colBytesT = align32(hidden * static_cast<uint32_t>(sizeof(Element)));
        uint32_t colBytesF = align32(hidden * static_cast<uint32_t>(sizeof(float)));
        LocalTensor<Element> ubRowT = ub[off].template ReinterpretCast<Element>();
        LocalTensor<float> ubRowF;
        LocalTensor<float> ubXFp32;
        if constexpr (std::is_same_v<Element, float>) {
            ubRowF = ub[off + colBytesT].template ReinterpretCast<float>();
            ubXFp32 = ubRowT;
            off += colBytesT;
        } else {
            off += colBytesT;
            ubXFp32 = ub[off].template ReinterpretCast<float>();
            off += colBytesF;
            ubRowF = ub[off].template ReinterpretCast<float>();
        }
        off += colBytesF;
        LocalTensor<Element> ubY = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> ubIn1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<Element> ubOut1 = ub[off].template ReinterpretCast<Element>();
        off += colBytesT;
        LocalTensor<float> ubMean = ub[off].template ReinterpretCast<float>();
        off += 64 * sizeof(float);
        LocalTensor<float> ubTmp = ub[off].template ReinterpretCast<float>();
        off += 64 * sizeof(float);
        LocalTensor<float> ubGamma;
        bool gammaHoisted = false;
        if (hasGamma_) {
            uint32_t gammaAllBytes = align32(channels * hidden * static_cast<uint32_t>(sizeof(float)));
            gammaHoisted = gammaAllBytes <= 65536u;
            ubGamma = ub[off].template ReinterpretCast<float>();
            off += gammaHoisted ? gammaAllBytes : align32(hidden * static_cast<uint32_t>(sizeof(float)));
        }
        constexpr uint32_t ACC_MAX_ELEMS = 256;
        uint32_t accRows = hasInv_ && channels > 0 ? (ACC_MAX_ELEMS / channels > 0 ? ACC_MAX_ELEMS / channels : 1) : 1;
        uint32_t accElems = accRows * channels;
        LocalTensor<float> ubAcc = ub[off].template ReinterpretCast<float>();
        off += align32((hasInv_ && channels > 0 ? accElems : channels) * static_cast<uint32_t>(sizeof(float)));
        uint32_t onesElems = (hasInv_ && channels > 0) ? accElems : 8u;
        if (onesElems < 8u) {
            onesElems = 8u;
        }
        LocalTensor<float> ubOnes = ub[off].template ReinterpretCast<float>();
        off += align32(onesElems * static_cast<uint32_t>(sizeof(float)));
        LocalTensor<float> ubBrc = ub[off].template ReinterpretCast<float>();
        off += 8u * 32u;
        (void)off;
        Duplicate(ubOnes, 1.0f, onesElems);
        PipeBarrier<PIPE_V>();

        if (hasGamma_ && gammaHoisted) {
            for (uint32_t c = 0; c < channels; ++c) {
                DataCopyExtParams gammaParams{1, hidden * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> gammaPad{false, 0, 0, 0.f};
                DataCopyPad(ubGamma[c * hidden], gGamma[static_cast<int64_t>(c) * hidden], gammaParams, gammaPad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            Adds(ubGamma, ubGamma, 1.0f, channels * hidden);
            PipeBarrier<PIPE_V>();
        }

        constexpr int32_t kRep = 64;
        auto powerTwo = [](int32_t n1) {
            n1 |= n1 >> 1;
            n1 |= n1 >> 2;
            n1 |= n1 >> 4;
            n1 |= n1 >> 8;
            n1 |= n1 >> 16;
            return (n1 + 1) >> 1;
        };
        const uint32_t rowBytes = hidden * static_cast<uint32_t>(sizeof(Element));
        const bool rowBytesAligned = (rowBytes & 31u) == 0u;
        const int32_t count = static_cast<int32_t>(hidden);
        const int32_t body0 = count > kRep ? powerTwo(count) : count;
        const int32_t tail0 = count > kRep ? count - body0 : 0;
        const uint64_t maskCount = count > kRep ? static_cast<uint64_t>(kRep) : static_cast<uint64_t>(count);
        const float invHidden = count > 0 ? 1.0f / static_cast<float>(count) : 0.0f;
        DataCopyExtParams xParams;
        xParams.blockCount = 1;
        xParams.blockLen = rowBytes;
        xParams.srcStride = 0;
        xParams.dstStride = 0;
        DataCopyPadExtParams<Element> xPad{false, 0, 0, static_cast<Element>(0)};
        DataCopyExtParams gammaParams{1, hidden * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> gammaPad{false, 0, 0, 0.f};
        LocalTensor<Element> inSlot[2] = {ubRowT, ubIn1};
        LocalTensor<Element> outSlot[2] = {ubY, ubOut1};

        uint32_t pendingRows = 0;
        uint32_t flushBase = rowStart;
        static constexpr uint32_t kEv[2] = {EVENT_ID0, EVENT_ID1};
        SetFlag<HardEvent::V_MTE2>(kEv[0]);
        SetFlag<HardEvent::V_MTE2>(kEv[1]);
        SetFlag<HardEvent::MTE3_V>(kEv[0]);
        SetFlag<HardEvent::MTE3_V>(kEv[1]);
        if (channels > 0 && rowStart < rowEnd) {
            uint32_t headSlot = (rowStart * channels) & 1u;
            event_t headEv = static_cast<event_t>(kEv[headSlot]);
            WaitFlag<HardEvent::V_MTE2>(headEv);
            if (rowBytesAligned) {
                DataCopy(inSlot[headSlot], gX[static_cast<int64_t>(rowStart) * d], hidden);
            } else {
                DataCopyPad(inSlot[headSlot], gX[static_cast<int64_t>(rowStart) * d], xParams, xPad);
            }
            SetFlag<HardEvent::MTE2_V>(headEv);
        }
        const BinaryRepeatParams mulBrcParams{1, 1, 0, 8, 8, 0};
        uint32_t c = 0;
        uint32_t m = rowStart;
        const uint32_t mcBegin = rowStart * channels;
        const uint32_t mcEnd = rowEnd * channels;
        for (uint32_t mc = mcBegin; mc < mcEnd; ++mc) {
            uint32_t slot = mc & 1u;
            event_t ev = static_cast<event_t>(kEv[slot]);
            WaitFlag<HardEvent::MTE2_V>(ev);
            bool hasNext = mc + 1u < mcEnd;
            if (hasNext) {
                uint32_t nextC = c + 1u;
                uint32_t nextM = m;
                if (nextC == channels) {
                    nextC = 0;
                    nextM = m + 1u;
                }
                uint32_t nxt = slot ^ 1u;
                event_t evN = static_cast<event_t>(kEv[nxt]);
                WaitFlag<HardEvent::V_MTE2>(evN);
                int64_t nxtOff = static_cast<int64_t>(nextM) * d + static_cast<int64_t>(nextC) * hidden;
                if (rowBytesAligned) {
                    DataCopy(inSlot[nxt], gX[nxtOff], hidden);
                } else {
                    DataCopyPad(inSlot[nxt], gX[nxtOff], xParams, xPad);
                }
                SetFlag<HardEvent::MTE2_V>(evN);
            }
            LocalTensor<Element> curIn = inSlot[slot];
            if constexpr (std::is_same_v<Element, float>) {
                Mul(ubRowF, curIn, curIn, hidden);
            } else {
                Cast(ubXFp32, curIn, RoundMode::CAST_NONE, hidden);
                SetFlag<HardEvent::V_MTE2>(ev);
                PipeBarrier<PIPE_V>();
                Mul(ubRowF, ubXFp32, ubXFp32, hidden);
            }
            PipeBarrier<PIPE_V>();
            if (count > kRep) {
                if (tail0 > 0) {
                    Add(ubRowF, ubRowF, ubRowF[body0], tail0);
                    PipeBarrier<PIPE_V>();
                }
                int32_t body = body0;
                while (body > kRep) {
                    body /= 2;
                    Add(ubRowF, ubRowF, ubRowF[body], body);
                    PipeBarrier<PIPE_V>();
                }
            }
            AscendCUtils::SetMask<float>(maskCount);
            if (g_coreType == AIV) {
                if (hasInv_) {
                    WholeReduceSum<float, false>(ubAcc[pendingRows * channels + c], ubRowF, static_cast<uint64_t>(kRep),
                                                 1, 0, 1, 0);
                } else {
                    WholeReduceSum<float, false>(ubTmp, ubRowF, static_cast<uint64_t>(kRep), 1, 0, 1, 0);
                }
            }
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            uint32_t brcLane = 0;
            if (hasInv_) {
                uint32_t accOff = pendingRows * channels + c;
                brcLane = accOff & 7u;
                Brcb(ubBrc, ubAcc[accOff - brcLane], 1, {1, 8});
            } else {
                Brcb(ubBrc, ubTmp, 1, {1, 8});
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<float> brcBlk = ubBrc[brcLane * 8];
            Muls(brcBlk, brcBlk, invHidden, 8);
            PipeBarrier<PIPE_V>();
            Adds(brcBlk, brcBlk, eps, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(brcBlk, brcBlk, 8);
            PipeBarrier<PIPE_V>();
            Div(brcBlk, ubOnes, brcBlk, 8);
            PipeBarrier<PIPE_V>();
            {
                constexpr uint32_t kCntrMax = 4096;
                uint32_t rowOff = 0;
                do {
                    uint32_t len = hidden - rowOff < kCntrMax ? hidden - rowOff : kCntrMax;
                    SetMaskCount();
                    SetVectorMask<float, MaskMode::COUNTER>(len);
                    if constexpr (std::is_same_v<Element, float>) {
                        Mul<float, false>(ubRowF[rowOff], curIn[rowOff], brcBlk, MASK_PLACEHOLDER, 1, mulBrcParams);
                    } else {
                        Mul<float, false>(ubRowF[rowOff], ubXFp32[rowOff], brcBlk, MASK_PLACEHOLDER, 1, mulBrcParams);
                    }
                    PipeBarrier<PIPE_V>();
                    rowOff += len;
                } while (rowOff < hidden);
                SetMaskNorm();
                ResetMask();
                if constexpr (std::is_same_v<Element, float>) {
                    SetFlag<HardEvent::V_MTE2>(ev);
                }
            }
            if (hasGamma_) {
                if (gammaHoisted) {
                    Mul(ubRowF, ubRowF, ubGamma[c * hidden], hidden);
                    PipeBarrier<PIPE_V>();
                } else {
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(ubGamma, gGamma[static_cast<int64_t>(c) * hidden], gammaParams, gammaPad);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    Adds(ubGamma, ubGamma, 1.0f, hidden);
                    PipeBarrier<PIPE_V>();
                    Mul(ubRowF, ubRowF, ubGamma, hidden);
                    PipeBarrier<PIPE_V>();
                }
            }
            WaitFlag<HardEvent::MTE3_V>(ev);
            if constexpr (!std::is_same_v<Element, float>) {
                Cast(outSlot[slot], ubRowF, RoundMode::CAST_RINT, hidden);
                PipeBarrier<PIPE_V>();
            } else {
                DataCopy(outSlot[slot], ubRowF, hidden);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            int64_t outOff = static_cast<int64_t>(m) * d + static_cast<int64_t>(c) * hidden;
            if (rowBytesAligned) {
                DataCopy(gXn[outOff], outSlot[slot], hidden);
            } else {
                HcStoreGmElems(gXn, outOff, outSlot[slot], hidden, ubMean.template ReinterpretCast<Element>());
            }
            SetFlag<HardEvent::MTE3_V>(ev);
            if (c + 1u == channels) {
                if (hasInv_) {
                    ++pendingRows;
                    if (pendingRows == accRows || m + 1u == rowEnd) {
                        uint32_t accNum = pendingRows * channels;
                        Muls(ubAcc, ubAcc, invHidden, accNum);
                        PipeBarrier<PIPE_V>();
                        Adds(ubAcc, ubAcc, eps, accNum);
                        PipeBarrier<PIPE_V>();
                        Sqrt(ubAcc, ubAcc, accNum);
                        PipeBarrier<PIPE_V>();
                        Div(ubAcc, ubOnes, ubAcc, accNum);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                        DataCopyExtParams flushParams;
                        flushParams.blockCount = 1;
                        flushParams.blockLen = accNum * static_cast<uint32_t>(sizeof(float));
                        flushParams.srcStride = 0;
                        flushParams.dstStride = 0;
                        DataCopyPad(gInvRms[static_cast<int64_t>(flushBase) * channels], ubAcc, flushParams);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        pendingRows = 0;
                        flushBase = m + 1u;
                    }
                }
                c = 0;
                ++m;
            } else {
                ++c;
            }
        }
        WaitFlag<HardEvent::V_MTE2>(kEv[0]);
        WaitFlag<HardEvent::V_MTE2>(kEv[1]);
        WaitFlag<HardEvent::MTE3_V>(kEv[0]);
        WaitFlag<HardEvent::MTE3_V>(kEv[1]);
    }

private:
    AscendC::GlobalTensor<Element> gX_;
    AscendC::GlobalTensor<Element> gXn_;
    AscendC::GlobalTensor<float> gGamma_;
    AscendC::GlobalTensor<float> gInvRms_;
    AscendC::GlobalTensor<Element> gPrevOut_;
    AscendC::GlobalTensor<Element> gPrevInject_;
    AscendC::GlobalTensor<Element> gCombinedOut_;
    bool hasGamma_ = false;
    bool hasInv_ = false;
    bool hasCombine_ = false;
    bool hasPrevInject_ = false;
};

} // namespace Catlass::Epilogue
