// SPDX-License-Identifier: Apache-2.0
// One AIV builds the FA and FD records for all schedule sections.
#include "qmla_fast_meta_tiling.h"
#include "kernel_operator.h"

namespace {
constexpr uint32_t kMBase = 64U;
constexpr uint32_t kS2Base = 256U;
constexpr uint32_t kRecStride = 16U;
constexpr uint32_t kMaxCores = 64U;
constexpr uint32_t kMaxSplits = 64U;

struct SplitInfo {
    uint32_t b;
    uint32_t m;
    uint32_t actM;
    uint32_t wsStart;
    uint32_t wsCount;
};

__aicore__ inline void BuildSchedule(
    GM_ADDR lengths, GM_ADDR cu, GM_ADDR used,
    GM_ADDR schedule, uint32_t requests, uint32_t heads, uint32_t cores, uint32_t schedCols, uint32_t secNum)
{
    using namespace AscendC;
    if (GetBlockIdx() != 0) return;

    const uint32_t aivNum = cores * 2U;
    GlobalTensor<int32_t> lenGm, cuGm, usedGm;
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lengths, requests);
    cuGm.SetGlobalBuffer((__gm__ int32_t*)cu, requests + 1U);
    usedGm.SetGlobalBuffer((__gm__ int32_t*)used, requests);

    // Invalidate scalar D-cache so dynamic ACLGraph updates to lengths/used/cu are always visible!
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(lenGm);

    // Reuse a single section of UB while emitting
    // the FA and FD regions to their separate locations in the reader's table.
    const uint32_t faWords = cores * kRecStride;
    const uint32_t fdWords = aivNum * kRecStride;
    const uint32_t faSecOff = kRecStride;
    const uint32_t fdSecOff = faSecOff + faWords;
    LocalTensor<uint32_t> ubOut(TPosition::VECIN, 0U, fdSecOff + fdWords);
    GlobalTensor<uint32_t> schedGm;
    schedGm.SetGlobalBuffer((__gm__ uint32_t*)schedule, schedCols);

    // Graph buffers include inactive rows. Form grouped sections from the live
    // prefix on device, since the same captured graph can replay smaller batches.
    uint32_t scheduledRows = requests;
    if (secNum == 0U) {
        while (scheduledRows > 1U) {
            const uint32_t last = scheduledRows - 1U;
            const int32_t live = used != nullptr ? usedGm.GetValue(last)
                                                  : cuGm.GetValue(last + 1U) - cuGm.GetValue(last);
            if (live > 0) break;
            --scheduledRows;
        }
        secNum = scheduledRows <= 64U ? (scheduledRows < 8U ? scheduledRows : 8U) : scheduledRows;
        // DCP8 gathers 96 heads for history; the current chunk keeps 12 local heads.
        if (heads == 96U && scheduledRows == 64U) secNum = 2U;
    }
    uint32_t needInit = 0U;
    uint32_t anyFd = 0U;
    for (uint32_t sec = 0; sec < secNum; ++sec) {
        const uint32_t bBegin = secNum == scheduledRows ? sec : sec * scheduledRows / secNum;
        const uint32_t bEnd = secNum == scheduledRows ? sec + 1U : (sec + 1U) * scheduledRows / secNum;
        Duplicate(ubOut, 0U, fdSecOff + fdWords);
        PipeBarrier<PIPE_ALL>();
        uint64_t secWeight = 0;
        for (uint32_t b = bBegin; b < bEnd; ++b) {
            int32_t s1i = (used != nullptr) ? usedGm.GetValue(b) : (cuGm.GetValue(b + 1U) - cuGm.GetValue(b));
            int32_t s2i = lenGm.GetValue(b);
            if (s1i > 0 && s2i <= 0) needInit = 1U;
            uint32_t s1 = s1i > 0 ? static_cast<uint32_t>(s1i) : 0U;
            uint32_t s2 = s2i > 0 ? static_cast<uint32_t>(s2i) : 0U;
            if (s1 == 0U || s2 == 0U) continue;
            uint32_t gS1 = s1 * heads;
            uint32_t mTiles = (gS1 + kMBase - 1U) / kMBase;
            uint32_t s2Tiles = (s2 + kS2Base - 1U) / kS2Base;
            for (uint32_t m = 0; m < mTiles; ++m) {
                uint32_t rem = gS1 - m * kMBase;
                uint32_t actM = rem > kMBase ? kMBase : rem;
                uint32_t w = (actM > 32U) ? 9U : 8U;
                secWeight += static_cast<uint64_t>(s2Tiles) * w;
            }
        }


        uint32_t faHasWork[kMaxCores];
        uint32_t faHasWs[kMaxCores];
        for (uint32_t c = 0; c < cores; ++c) {
            faHasWork[c] = 0U;
            faHasWs[c] = 0U;
        }

        SplitInfo splits[kMaxSplits];
        uint32_t numSplits = 0U;
        uint32_t nextWs = 0U;
        uint64_t curW = 0;
        uint32_t curCore = 0U;
        uint64_t curCoreEndW = (secWeight + cores - 1U) / cores;

        for (uint32_t b = bBegin; b < bEnd; ++b) {
            int32_t s1i = (used != nullptr) ? usedGm.GetValue(b) : (cuGm.GetValue(b + 1U) - cuGm.GetValue(b));
            int32_t s2i = lenGm.GetValue(b);
            uint32_t s1 = s1i > 0 ? static_cast<uint32_t>(s1i) : 0U;
            uint32_t s2 = s2i > 0 ? static_cast<uint32_t>(s2i) : 0U;
            if (s1 == 0U || s2 == 0U) continue;
            uint32_t gS1 = s1 * heads;
            uint32_t mTiles = (gS1 + kMBase - 1U) / kMBase;
            uint32_t s2Tiles = (s2 + kS2Base - 1U) / kS2Base;

            for (uint32_t m = 0; m < mTiles; ++m) {
                uint32_t rem = gS1 - m * kMBase;
                uint32_t actM = rem > kMBase ? kMBase : rem;
                uint32_t w = (actM > 32U) ? 9U : 8U;
                uint32_t s2Pos = 0U;
                uint32_t splitWsStart = nextWs;
                uint32_t splitCount = 0U;

                while (s2Pos < s2Tiles) {
                    while (curCore + 1U < cores && curW >= curCoreEndW) {
                        curCore++;
                        curCoreEndW = (static_cast<uint64_t>(curCore + 1U) * secWeight + cores - 1U) / cores;
                    }
                    uint32_t s2Rem = s2Tiles - s2Pos;
                    uint32_t take = s2Rem;
                    if (curCore + 1U < cores) {
                        uint64_t wBudget = curCoreEndW - curW;
                        uint32_t fit = static_cast<uint32_t>((wBudget + w - 1U) / w);
                        if (fit == 0U) fit = 1U;
                        if (fit < take) take = fit;
                    }
                    uint32_t s2Fin = s2Pos + take;
                    bool isSplit = (s2Pos > 0U) || (s2Fin < s2Tiles);
                    uint32_t wsSlot = 0U;
                    if (isSplit) {
                        wsSlot = nextWs++;
                        splitCount++;
                    }
                    uint32_t faOff = faSecOff + curCore * kRecStride;
                    if (!faHasWork[curCore]) {
                        faHasWork[curCore] = 1U;
                        ubOut.SetValue(faOff + 0U, b);
                        ubOut.SetValue(faOff + 1U, m);
                        ubOut.SetValue(faOff + 2U, s2Pos);
                    }
                    if (isSplit && !faHasWs[curCore]) {
                        faHasWs[curCore] = 1U;
                        ubOut.SetValue(faOff + 6U, wsSlot);
                    }
                    if (s2Fin < s2Tiles) {
                        ubOut.SetValue(faOff + 3U, b);
                        ubOut.SetValue(faOff + 4U, m);
                        ubOut.SetValue(faOff + 5U, s2Fin);
                    } else if (m + 1U < mTiles) {
                        ubOut.SetValue(faOff + 3U, b);
                        ubOut.SetValue(faOff + 4U, m + 1U);
                        ubOut.SetValue(faOff + 5U, 0U);
                    } else {
                        ubOut.SetValue(faOff + 3U, b + 1U);
                        ubOut.SetValue(faOff + 4U, 0U);
                        ubOut.SetValue(faOff + 5U, 0U);
                    }
                    curW += static_cast<uint64_t>(take) * w;
                    s2Pos = s2Fin;
                }
                if (splitCount > 0U && numSplits < kMaxSplits) {
                    splits[numSplits].b = b;
                    splits[numSplits].m = m;
                    splits[numSplits].actM = actM;
                    splits[numSplits].wsStart = splitWsStart;
                    splits[numSplits].wsCount = splitCount;
                    numSplits++;
                }
            }
        }

        if (numSplits > 0U) {
            anyFd = 1U;
            uint32_t aivPerSplit[kMaxSplits];
            uint32_t assigned = 0U;
            uint32_t totalRows = 0U;
            for (uint32_t s = 0; s < numSplits; ++s) totalRows += splits[s].actM;
            for (uint32_t s = 0; s < numSplits; ++s) {
                uint32_t n = (splits[s].actM * aivNum) / totalRows;
                if (n == 0U) n = 1U;
                if (n > splits[s].actM) n = splits[s].actM;
                aivPerSplit[s] = n;
                assigned += n;
            }
            while (assigned > aivNum) {
                for (uint32_t s = 0; s < numSplits && assigned > aivNum; ++s) {
                    if (aivPerSplit[s] > 1U) { aivPerSplit[s]--; assigned--; }
                }
            }
            while (assigned < aivNum) {
                bool grew = false;
                for (uint32_t s = 0; s < numSplits && assigned < aivNum; ++s) {
                    if (aivPerSplit[s] < splits[s].actM) {
                        aivPerSplit[s]++;
                        assigned++;
                        grew = true;
                    }
                }
                if (!grew) break;
            }

            uint32_t aivCur = 0U;
            for (uint32_t s = 0; s < numSplits; ++s) {
                uint32_t nAiv = aivPerSplit[s];
                uint32_t baseRows = splits[s].actM / nAiv;
                uint32_t remRows = splits[s].actM % nAiv;
                uint32_t rowPos = 0U;
                for (uint32_t j = 0; j < nAiv; ++j) {
                    uint32_t cnt = baseRows + (j < remRows ? 1U : 0U);
                    uint32_t fdOff = fdSecOff + aivCur * kRecStride;
                    ubOut.SetValue(fdOff + 0U, splits[s].b);
                    ubOut.SetValue(fdOff + 1U, splits[s].m);
                    ubOut.SetValue(fdOff + 2U, splits[s].wsStart);
                    ubOut.SetValue(fdOff + 3U, splits[s].wsCount);
                    ubOut.SetValue(fdOff + 4U, rowPos);
                    ubOut.SetValue(fdOff + 5U, cnt);
                    rowPos += cnt;
                    aivCur++;
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(schedGm[kRecStride + sec * faWords], ubOut[faSecOff], faWords);
        DataCopy(schedGm[kRecStride + secNum * faWords + sec * fdWords], ubOut[fdSecOff], fdWords);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // Header [0..15]
    ubOut.SetValue(0U, secNum);
    ubOut.SetValue(1U, anyFd);
    ubOut.SetValue(2U, kMBase);
    ubOut.SetValue(3U, kS2Base);
    ubOut.SetValue(4U, cores);
    ubOut.SetValue(5U, aivNum);
    ubOut.SetValue(15U, needInit);

    PipeBarrier<PIPE_ALL>();
    DataCopy(schedGm, ubOut, kRecStride);
    PipeBarrier<PIPE_ALL>();
}
}  // namespace

extern "C" __global__ __aicore__ void qmla_fast_meta(
    GM_ADDR lengths, GM_ADDR cu, GM_ADDR used, GM_ADDR schedule, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(QmlaFastMetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(QmlaFastMetaTilingData, data, tiling);
    BuildSchedule(lengths, cu, used, schedule, data.requests, data.heads, data.cores,
                  data.scheduleCols, data.sections);
}
