#ifndef LIM_SIMT_WIDE_POSTPROCESS_ALGORITHMS_H
#define LIM_SIMT_WIDE_POSTPROCESS_ALGORITHMS_H

#include "lim_simt_postprocess_algorithms.h"

namespace lim_simt {

__simt_callee__ inline bool ValidWidePair(
    __gm__ const int32_t *pool, uint64_t rowBase,
    int32_t source, int32_t destination, int32_t victim,
    uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget)
{
    // Preserve the wide path's checked-update contract. Short-circuit before
    // any GM access when an address or slot is outside the request's range.
    return ValidPair(source, destination, victim, offloadStart, offloadEnd, budget) &&
        source != victim &&
        pool[rowBase + static_cast<uint32_t>(victim)] == destination;
}

template <typename SourcePtr>
__simt_callee__ inline uint32_t LowerBoundWideSlot(
    int32_t source, SourcePtr sources, uint32_t cursor, uint32_t right)
{
    while (cursor < right) {
        const uint32_t middle = cursor + (right - cursor) / 2U;
        if (sources[middle] < source) cursor = middle + 1U;
        else right = middle;
    }
    return cursor;
}

// Use the same search for UB and GM COPY lists. Walk short sorted runs,
// jumping ahead by binary search when successive misses are far apart.
template <typename SourcePtr>
__simt_callee__ inline uint32_t SeekWideSlot(
    int32_t source, SourcePtr sources, uint32_t cursor, uint32_t count)
{
    const uint32_t limit = cursor + 8U < count ? cursor + 8U : count;
    while (cursor < limit && sources[cursor] < source) ++cursor;
    return cursor < limit || cursor == count ? cursor : LowerBoundWideSlot(source, sources, cursor, count);
}

template <typename SourcePtr, typename DestinationPtr>
__simt_callee__ inline void RepairWideMissGroup(
    __ubuf__ const int32_t *routeSources, SourcePtr unionSources, DestinationPtr unionDestinations,
    __ubuf__ int32_t *output, uint32_t thread, uint32_t threads,
    uint32_t length0, uint32_t length1, uint32_t length2, uint32_t length3, uint32_t count)
{
    constexpr uint32_t group = 8U;
    const uint32_t lengths[4] = {length0, length1, length2, length3};
    const uint32_t end0 = (length0 + group - 1U) / group;
    const uint32_t end1 = end0 + (length1 + group - 1U) / group;
    const uint32_t end2 = end1 + (length2 + group - 1U) / group;
    const uint32_t total = end2 + (length3 + group - 1U) / group;
    for (uint32_t task = thread; task < total; task += threads) {
        const uint32_t route = static_cast<uint32_t>(task >= end0) +
            static_cast<uint32_t>(task >= end1) + static_cast<uint32_t>(task >= end2);
        const uint32_t begin = route == 0U ? 0U : (route == 1U ? end0 : (route == 2U ? end1 : end2));
        const uint32_t first = (task - begin) * group;
        const uint32_t end = first + group < lengths[route] ? first + group : lengths[route];
        const uint32_t base = route * REPAIR_TOPK;
        uint32_t cursor = LowerBoundWideSlot(routeSources[base + first], unionSources, 0U, count);
        for (uint32_t i = first; i < end; ++i) {
            const int32_t source = routeSources[base + i];
            cursor = SeekWideSlot(source, unionSources, cursor, count);
            output[base + i] = cursor < count && unionSources[cursor] == source
                ? unionDestinations[cursor] : -1;
        }
    }
}

} // namespace lim_simt
#endif
