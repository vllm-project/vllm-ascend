#ifndef LIM_SIMT_POSTPROCESS_H
#define LIM_SIMT_POSTPROCESS_H

#include "lim_simt_config.h"
#if LIM_SIMT_POSTPROCESS
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "lim_simt_postprocess_algorithms.h"

namespace lim_simt {

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void PublishRankedCounts(
    __gm__ const int32_t *routeStatus, __gm__ const int32_t *requestStatus,
    __gm__ int32_t *routeCounts, __gm__ int32_t *requestCounts,
    uint32_t routes, uint32_t batches)
{
    for (uint32_t i = threadIdx.x; i < routes; i += blockDim.x) routeCounts[i] = routeStatus[i * 8U];
    for (uint32_t i = threadIdx.x; i < batches; i += blockDim.x) requestCounts[i] = requestStatus[i * 8U];
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ProtectRankedHits(
    __ubuf__ const int32_t *hits, __ubuf__ uint8_t *sourceHigh,
    uint32_t rowLength, uint32_t rows, uint32_t budget, uint8_t protectedSlot)
{
    // A single TopK row contains each hot slot at most once.
    // Slots can repeat across routes; finish one row before marking the next.
    for (uint32_t row = 0U; row < rows; ++row) {
        if (row != 0U) asc_syncthreads();
        for (uint32_t i = threadIdx.x; i < rowLength; i += blockDim.x) {
            const uint32_t slot = static_cast<uint32_t>(hits[row * rowLength + i]);
            if (slot < budget) sourceHigh[slot] = protectedSlot;
        }
    }
}

template <bool ReduceScores, bool Shared = false, bool Mixed = false>
__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ScatterRankedVictimTile(
    __ubuf__ const uint32_t *indices, __ubuf__ const int32_t *pool,
    __ubuf__ const uint16_t *scores,
    __ubuf__ uint16_t *keys, __ubuf__ uint16_t *sourceLow, __ubuf__ uint8_t *sourceHigh,
    uint32_t start, uint32_t count, uint8_t protectedSlot, uint32_t pitch, uint32_t routes,
    __gm__ uint32_t *records, __gm__ const uint32_t *bitmap, uint32_t blockShift, uint32_t firstVisible)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t offset = indices[i];
        const uint32_t slot = static_cast<uint32_t>(pool[offset]);
        if constexpr (!Shared) {
            if (sourceHigh[slot] == protectedSlot) continue;
        }
        const uint32_t source = start + offset;
        uint32_t firstRoute = 0U;
        if constexpr (Mixed) {
            const uint32_t block = source >> blockShift;
            if ((bitmap[block / 32U] & (1U << (block % 32U))) == 0U) continue;
            if constexpr (ReduceScores) {
                if (source >= firstVisible) firstRoute = source - firstVisible + 1U;
            }
        }
        uint16_t score = scores[firstRoute * pitch + offset];
        if constexpr (ReduceScores) {
            // Sparse wide tiles reduce only occupied, unprotected slots.
            // Zero is already the smallest sortable BF16 key.
            for (uint32_t route = firstRoute + 1U; route < routes && score != 0U; ++route) {
                const uint16_t next = scores[route * pitch + offset];
                score = next < score ? next : score;
            }
        }
        if constexpr (Shared) {
            // A ready Pool maps each occupied slot to exactly one source.
            asc_stcg(records + slot * 2U, source + 1U);
            asc_stcg(records + slot * 2U + 1U, static_cast<uint32_t>(static_cast<uint16_t>(~score)));
        } else {
            keys[slot] = static_cast<uint16_t>(~score);
            sourceLow[slot] = static_cast<uint16_t>(source);
            sourceHigh[slot] = static_cast<uint8_t>(source >> 16U);
        }
    }
    if constexpr (Shared) asc_threadfence();
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ImportRankedRecords(
    __ubuf__ const uint32_t *records, __ubuf__ uint16_t *keys, __ubuf__ uint16_t *sourceLow,
    __ubuf__ uint8_t *sourceHigh, uint32_t count, uint8_t protectedSlot)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t encoded = records[i * 2U];
        if (encoded != 0U && sourceHigh[i] != protectedSlot) {
            const uint32_t source = encoded - 1U;
            keys[i] = static_cast<uint16_t>(records[i * 2U + 1U]);
            sourceLow[i] = static_cast<uint16_t>(source);
            sourceHigh[i] = static_cast<uint8_t>(source >> 16U);
        }
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void ExcludeRankedSentinelTies(
    __ubuf__ uint16_t *keys, __ubuf__ const uint8_t *sourceHigh, uint32_t width, uint8_t protectedSlot)
{
    // Called only after cutoff and strictly better slots have been selected.
    for (uint32_t slot = threadIdx.x; slot < width; slot += blockDim.x) {
        if (sourceHigh[slot] >= protectedSlot) keys[slot] = 1U;
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void MergeRankedShard(
    __ubuf__ uint16_t *keys, __ubuf__ uint16_t *sourceLow, __ubuf__ uint8_t *sourceHigh,
    __ubuf__ const uint16_t *shardKeys, __ubuf__ const uint16_t *shardLow,
    __ubuf__ const uint8_t *shardHigh, uint32_t width, uint8_t protectedSlot)
{
    for (uint32_t slot = threadIdx.x; slot < width; slot += blockDim.x) {
        if (sourceHigh[slot] == protectedSlot || shardHigh[slot] >= protectedSlot) continue;
        keys[slot] = shardKeys[slot];
        sourceLow[slot] = shardLow[slot];
        sourceHigh[slot] = shardHigh[slot];
    }
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void AppendRankedTies(
    __ubuf__ uint16_t *selected, __ubuf__ const uint16_t *ties, uint32_t offset, uint32_t count)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        selected[offset + i] = ties[i];
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void CommitRankedVictims(
    __gm__ int32_t *pool, __ubuf__ const uint16_t *selected,
    __ubuf__ const uint16_t *sourceLow, __ubuf__ const uint8_t *sourceHigh,
    __ubuf__ const int32_t *sources, __ubuf__ int32_t *slots, __ubuf__ int32_t *victims,
    __ubuf__ uint32_t *valid, uint32_t count, uint32_t start, uint32_t end, uint32_t budget)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t slot = selected[i];
        if (slot >= budget) {
            asc_atomic_min(valid, 0U);
            continue;
        }
        const int32_t victim = static_cast<int32_t>(
            (static_cast<uint32_t>(sourceHigh[slot]) << 16U) | sourceLow[slot]);
        const int32_t destination = static_cast<int32_t>(slot);
        if (!ValidPair(sources[i], destination, victim, start, end, budget) || pool[victim] != destination) {
            asc_atomic_min(valid, 0U);
            continue;
        }
        slots[i] = destination;
        victims[i] = victim;
    }
    // Complete every reverse-map and range check before changing Pool.
    asc_syncthreads();
    if (valid[0] == 0U) return;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        UpdatePair(pool, 0U, sources[i], slots[i], victims[i]);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void DecodeRankedVictims(
    __ubuf__ const uint16_t *selected, __ubuf__ const uint16_t *sourceLow,
    __ubuf__ const uint8_t *sourceHigh, __ubuf__ int32_t *slots,
    __ubuf__ int32_t *sources, uint32_t count)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t slot = selected[i];
        slots[i] = static_cast<int32_t>(slot);
        sources[i] = static_cast<int32_t>((static_cast<uint32_t>(sourceHigh[slot]) << 16U) |
                                         sourceLow[slot]);
    }
}

#if LIM_SIMT_VICTIM_UNPACK
__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void UnpackVictims(
    __ubuf__ const uint32_t *payloads,
    __ubuf__ int32_t *destinations,
    __ubuf__ int32_t *victimSources, uint32_t count,
    uint32_t sourcePage)
{
    // Disjoint output elements, no reduction/atomics or GM reads. The
    // caller supplies the original min(compactCount, remaining) prefix.
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        UnpackVictim(payloads[i], destinations, victimSources, i, sourcePage);
    }
}
#endif

__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void RepairMissSlots(
    __ubuf__ const int32_t *routePairs,
    __ubuf__ const int32_t *unionSources,
    __ubuf__ const int32_t *unionDestinations,
    __ubuf__ int32_t *output, uint32_t length, uint32_t unionCount)
{
    for (uint32_t i = threadIdx.x; i < length; i += blockDim.x) {
        // Binary search the immutable UB union, NOT the just-updated GM
        // reverse map. All routes sharing a miss consequently get one slot.
        output[i] = LookupSlot(
            routePairs[i * 2U + 1U], unionSources, unionDestinations, unionCount);
    }
}

#if LIM_SIMT_BATCHED_REPAIR
__simt_vf__ __launch_bounds__(LIM_SIMT_THREADS) inline void RepairMissSlotsBatched(
    __ubuf__ const int32_t *routePairs,
    __ubuf__ const int32_t *unionSources,
    __ubuf__ const int32_t *unionDestinations,
    __ubuf__ int32_t *output, uint32_t length0, uint32_t length1,
    uint32_t length2, uint32_t length3, uint32_t unionCount)
{
    const uint32_t end0 = length0;
    const uint32_t end1 = end0 + length1;
    const uint32_t end2 = end1 + length2;
    const uint32_t total = end2 + length3;
    for (uint32_t index = threadIdx.x; index < total; index += blockDim.x) {
        RepairBatchedMiss(routePairs, unionSources, unionDestinations, output,
                         index, end0, end1, end2, unionCount);
    }
}
#endif

} // namespace lim_simt
#endif
#endif
