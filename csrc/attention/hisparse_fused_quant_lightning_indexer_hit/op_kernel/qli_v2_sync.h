// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_SYNC_H
#define VLLM_HISPARSE_QLIH_QLI_V2_SYNC_H

#include <cstdint>

#include "kernel_operator.h"
#include "qli_v2_contract.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"

namespace qlih {

constexpr uint32_t AIV_PHASE_BARRIER_ID = 13;
constexpr uint32_t AIV_PHASE_BARRIER_MODE = 0;
constexpr uint32_t MIX_CROSS_CORE_MODE = 4;
constexpr uint32_t AIV0_AIV1_FLAG_OFFSET = 16;

template <AscendC::HardEvent Event>
__aicore__ inline void SyncLocalPipe(AscendC::HardEvent value)
{
    using namespace AscendC;
    const event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(value));
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

__aicore__ inline void VectorPipeBarrier()
{
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void GlobalWritePipeBarrier()
{
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Every launched AIV, including idle AIVs, must execute the same phase sequence.
__aicore__ inline void AivPhaseBarrier()
{
    AscendC::SyncAll();
}

template <uint32_t Mode = MIX_CROSS_CORE_MODE>
__aicore__ inline void AicSetFlag(uint32_t flag)
{
    AscendC::CrossCoreSetFlag<Mode, PIPE_FIX>(flag);
}

template <uint32_t Mode = MIX_CROSS_CORE_MODE>
__aicore__ inline void AicWaitFlag(uint32_t flag)
{
    AscendC::CrossCoreWaitFlag<Mode, PIPE_FIX>(flag);
}

template <uint32_t Mode = MIX_CROSS_CORE_MODE>
__aicore__ inline void AivSetFlag(uint32_t flag)
{
    AscendC::CrossCoreSetFlag<Mode, PIPE_V>(flag);
}

template <uint32_t Mode = MIX_CROSS_CORE_MODE>
__aicore__ inline void AivWaitFlag(uint32_t flag)
{
    AscendC::CrossCoreWaitFlag<Mode, PIPE_V>(flag);
}

__aicore__ inline void AicPublishToBothAivs(uint32_t flag)
{
    AicSetFlag(flag);
    AicSetFlag(flag + AIV0_AIV1_FLAG_OFFSET);
}

__aicore__ inline void AicConsumeFromBothAivs(uint32_t flag)
{
    AicWaitFlag(flag);
    AicWaitFlag(flag + AIV0_AIV1_FLAG_OFFSET);
}

template <typename T>
__simt_callee__ inline void L2Store(__gm__ T *address, T value)
{
    asc_stcg(address, value);
}

template <typename T>
__simt_callee__ inline T L2Load(__gm__ const T *address)
{
    // CANN 9.1's load intrinsic takes a non-const GM pointer.
    return asc_ldcg(const_cast<__gm__ T *>(address));
}

} // namespace qlih
#endif
