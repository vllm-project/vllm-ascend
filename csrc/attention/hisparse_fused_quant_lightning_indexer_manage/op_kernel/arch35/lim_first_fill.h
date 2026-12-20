#ifndef LIM_FIRST_FILL_H
#define LIM_FIRST_FILL_H

#include "kernel_operator.h"
#include "lim_pool_contract.h"

namespace lim_first_fill {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Sync()
{
    const event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

__aicore__ inline void ClearPool(
    GlobalTensor<int32_t> poolRow, LocalTensor<int32_t> scratch, uint32_t capacity, uint32_t chunk)
{
    Duplicate(scratch, lim_pool_contract::INVALID_POOL_SLOT, chunk);
    PipeBarrier<PIPE_V>();
    Sync<HardEvent::V_MTE3>();
    for (uint32_t offset = 0; offset < capacity; offset += chunk) {
        const uint32_t length = capacity - offset < chunk ? capacity - offset : chunk;
        DataCopyPad(poolRow[offset], scratch,
            {1, static_cast<uint16_t>(length * sizeof(int32_t)), 0, 0});
    }
    Sync<HardEvent::MTE3_S>();
}

__aicore__ inline void PublishDestinations(
    GlobalTensor<int32_t> destinations, LocalTensor<int32_t> scratch, uint32_t budget, uint32_t chunk,
    uint32_t slotBase = 0U)
{
    for (uint32_t offset = 0; offset < budget; offset += chunk) {
        const uint32_t length = budget - offset < chunk ? budget - offset : chunk;
        Arange<int32_t>(scratch, static_cast<int32_t>(slotBase + offset), 1, static_cast<int32_t>(chunk));
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE3>();
        DataCopyPad(destinations[offset], scratch,
            {1, static_cast<uint16_t>(length * sizeof(int32_t)), 0, 0});
        Sync<HardEvent::MTE3_V>();
    }
}

} // namespace lim_first_fill
#endif
