#ifndef LIM_SIMT_WIDE_POSTPROCESS_H
#define LIM_SIMT_WIDE_POSTPROCESS_H

#include "lim_simt_postprocess.h"
#if LIM_SIMT_POSTPROCESS
#include "lim_simt_wide_postprocess_algorithms.h"

namespace lim_simt {

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void PackWideMissRow(
    __ubuf__ const uint32_t *sources, __ubuf__ uint32_t *keys, __ubuf__ uint32_t *payload,
    __ubuf__ uint32_t *valid, uint32_t count, uint32_t start, uint32_t end, uint32_t keyBase)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t source = sources[i];
        if (source < start || source >= end) {
            asc_atomic_min(valid, 0U);
            continue;
        }
        keys[i] = keyBase - source;
        payload[i] = source;
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ValidateMixedTopk(
    __gm__ const int32_t *sources, __gm__ const int32_t *slots,
    __ubuf__ uint32_t *valid, uint32_t routes, uint32_t finalLen, uint32_t budget)
{
    for (uint32_t i = threadIdx.x; i < routes * REPAIR_TOPK; i += blockDim.x) {
        const uint32_t visible = finalLen - (routes - 1U - i / REPAIR_TOPK);
        const bool padding = i % REPAIR_TOPK >= visible;
        const int32_t source = sources[i];
        const int32_t slot = slots[i];
        if (padding ? (source != -1 || slot != -1) :
            (static_cast<uint32_t>(source) >= visible ||
             (slot != -1 && static_cast<uint32_t>(slot) >= budget))) {
            asc_atomic_min(valid, 0U);
        }
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ValidateMixedMisses(
    __ubuf__ const int32_t *sources, __gm__ const uint32_t *bitmap,
    __gm__ const int32_t *pool, __ubuf__ uint32_t *valid,
    uint32_t count, uint32_t end, uint32_t blockShift, bool firstFill)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t source = static_cast<uint32_t>(sources[i]);
        const uint32_t block = source >> blockShift;
        if (source >= end || ((bitmap[block / 32U] >> (block % 32U)) & 1U) == 0U ||
            (!firstFill && pool[source] != lim_pool_contract::INVALID_POOL_SLOT))
            asc_atomic_min(valid, 0U);
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void InstallFirstFillChunk(
    __gm__ int32_t *pool, __ubuf__ const int32_t *sources, uint32_t firstSlot, uint32_t count)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        pool[static_cast<uint32_t>(sources[i])] = static_cast<int32_t>(firstSlot + i);
    asc_threadfence();
}


__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ApplyWideUpdatesChecked(
    __gm__ int32_t *pool, uint64_t rowBase,
    __ubuf__ const int32_t *sources,
    __ubuf__ const int32_t *destinations,
    __ubuf__ const int32_t *victims,
    __ubuf__ uint32_t *validPrefix,
    uint32_t count, uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget, bool commit)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        if (!ValidWidePair(pool, rowBase, sources[i], destinations[i],
                           victims[i], offloadStart, offloadEnd, budget))
            asc_atomic_min(validPrefix, i);
    }
    asc_syncthreads();
    if (threadIdx.x == 0U && validPrefix[0] != count) validPrefix[0] = 0U;
    asc_syncthreads();
    // For <=8192 rows this VF validates the whole request before writing.
    // Larger requests first validate every chunk with commit=false.
    if (commit) {
        for (uint32_t i = threadIdx.x; i < validPrefix[0]; i += blockDim.x)
            UpdatePair(pool, rowBase, sources[i], destinations[i], victims[i]);
        asc_threadfence();
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void CommitWideUpdates(
    __gm__ int32_t *pool, uint64_t rowBase,
    __ubuf__ const int32_t *sources,
    __ubuf__ const int32_t *destinations,
    __ubuf__ const int32_t *victims, uint32_t count)
{
    // Called only after all chunks have passed request-level validation.
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        UpdatePair(pool, rowBase, sources[i], destinations[i], victims[i]);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void RepairWideMissSlots(
    __ubuf__ const int32_t *routeSources,
    __ubuf__ const int32_t *unionSources,
    __ubuf__ const int32_t *unionDestinations,
    __ubuf__ int32_t *output, uint32_t length0, uint32_t length1,
    uint32_t length2, uint32_t length3, uint32_t unionCount)
{
    RepairWideMissGroup(routeSources, unionSources, unionDestinations, output,
                        threadIdx.x, blockDim.x, length0, length1, length2, length3, unionCount);
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void RepairWideMissSlotsGm(
    __ubuf__ const int32_t *routeSources,
    __gm__ const int32_t *unionSources,
    __gm__ const int32_t *unionDestinations,
    __ubuf__ int32_t *output, uint32_t length0, uint32_t length1,
    uint32_t length2, uint32_t length3, uint32_t unionCount)
{
    RepairWideMissGroup(routeSources, unionSources, unionDestinations, output,
                        threadIdx.x, blockDim.x, length0, length1, length2, length3, unionCount);
}

} // namespace lim_simt
#endif
#endif
