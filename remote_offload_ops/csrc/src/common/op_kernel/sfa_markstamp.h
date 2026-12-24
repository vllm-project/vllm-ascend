// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sfa_markstamp_config.h"
#include "kernel_operator.h"

namespace sfa_trace {
using namespace AscendC;
enum Phase : uint16_t {
    QueryBegin=0, L1Available=1, RouteReady=2, V0End=3, Output=4,
    WaitBegin=5, WaitEnd=6, PlanReady=7, FirstMiss=8,
    EpilogBegin=9, IndexDone=10, EpilogEnd=11,
    FirstInstallBegin=12, FirstInstallIssued=13, TailBegin=14,
    IndexMirrorRead=15, // v3不再加载owners。
    GatherBegin=16, GatherIssued=17, DequantBegin=18, DequantEnd=19,
    L1Issued=20, InstallIssued=21, RawReleased=22,
    V1Begin=23, V1End=24, V2Begin=25, V2End=26,
    IndexCompute=27, IndexPlanReady=31, // v3: 小批patch计划构造起止。
    IndexRecords=28, // 仅请求 Q0；全局 FinalDrainBegin 使用 batch31/query3，不冲突。
    FinalDrainBegin=28, AllSynced=29, FinalDone=30,
};
#if SFA_MARKSTAMP
template<pipe_t Pipe, Phase Stage>
__aicore__ inline void Stamp(uint32_t batch, uint32_t query) {
    if ASCEND_IS_AIV {
        // GetBlockIdx 是 kernel 的 AIV 编号，不是 profiler 的物理核编号。
#if SFA_MARKSTAMP_AIV >= 0
        if (AscendC::GetBlockIdx() != static_cast<uint32_t>(SFA_MARKSTAMP_AIV)) return;
#endif
        if (batch < 32 && query < 4) {
            AscendC::MarkStamp<Pipe>(static_cast<uint16_t>(batch*128 + query*32 + Stage));
        }
    }
}
#endif
}

#if SFA_MARKSTAMP
#define SFA_STAMP(pipe, phase, batch, query) \
    sfa_trace::Stamp<pipe, sfa_trace::phase>(batch, query)
// 只细看 S2 tile=1 的首个 raw chunk，不在每行/每次搬运处打点。
#define SFA_CHUNK_STAMP(pipe, phase) do { \
    if (runInfo.s2LoopCount == 1 && s2Start == sparseS2Start) \
        SFA_STAMP(pipe, phase, runInfo.boIdx, runInfo.s1oIdx); \
} while (0)
#else
#define SFA_STAMP(pipe, phase, batch, query) ((void)0)
#define SFA_CHUNK_STAMP(pipe, phase) ((void)0)
#endif
