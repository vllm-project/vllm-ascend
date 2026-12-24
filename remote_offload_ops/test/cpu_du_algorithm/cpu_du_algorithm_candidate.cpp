// SPDX-License-Identifier: Apache-2.0

#include "cpu_du_algorithm.h"

namespace cpu_du_algorithm {

namespace {

constexpr int32_t kUnvisited = -1;
constexpr int32_t kAllocated = -2;
constexpr int32_t kProtected = -3;

inline int32_t AllocateSlot(const Input& input, Scratch& scratch)
{
    if (scratch.freeCount > 0) {
        return scratch.freeSlots.data[--scratch.freeCount];
    }
    while (scratch.hitOrdinalBySlot.data[scratch.victimHand] != kUnvisited) {
        if (++scratch.victimHand == input.cacheBudget) {
            scratch.victimHand = 0;
        }
    }
    const int32_t slot = scratch.victimHand;
    if (++scratch.victimHand == input.cacheBudget) {
        scratch.victimHand = 0;
    }
    input.tokenToSlot.data[scratch.slotOwner.data[slot]] = -1;
    return slot;
}

}  // namespace

void PrepareCandidate(const Input& input, Scratch& scratch)
{
    scratch.freeCount = 0;
    scratch.victimHand = 0;
    for (int32_t slot = 0; slot < input.cacheBudget; ++slot) {
        scratch.slotOwner.data[slot] = -1;
        scratch.hitOrdinalBySlot.data[slot] = kUnvisited;
    }
    for (int32_t token = 0; token < input.tokenToSlot.length; ++token) {
        const int32_t slot = input.tokenToSlot.data[token];
        if (slot >= 0) {
            scratch.slotOwner.data[slot] = token;
        }
    }
    for (int32_t slot = 0; slot < input.cacheBudget; ++slot) {
        if (scratch.slotOwner.data[slot] < 0) {
            scratch.freeSlots.data[scratch.freeCount++] = slot;
        }
    }
}

void RunCandidate(const Input& input, const Output& output, Scratch& scratch)
{
    if (input.cacheBudget == 0) {
        for (int32_t query = 0; query < input.topkRows.rows; ++query) {
            int32_t* destinations = output.destinationSlots.Row(query);
            for (int32_t index = 0; index < kTopk; ++index) {
                destinations[index] = -1;
            }
            if (output.queryMissCounts.data != nullptr) {
                output.queryMissCounts.data[query] = 0;
            }
        }
        *output.uniqueMissCount = 0;
        if (output.unionHitCount != nullptr) {
            *output.unionHitCount = 0;
        }
        return;
    }

    const bool buildUnion = output.unionHitCount != nullptr;
    int32_t missCounts[kMaxQueries]{};
    int32_t uniqueMissCount = 0;
    int32_t unionHitCount = 0;

    for (int32_t query = 0; query < input.topkRows.rows; ++query) {
        const int32_t* topk = input.topkRows.Row(query);
        int32_t* destinations = output.destinationSlots.Row(query);
        int32_t hitCount = 0;
        int32_t missCount = 0;

        for (int32_t index = 0; index < kTopk; ++index) {
            const int32_t token = topk[index];
            int32_t& state = input.tokenToSlot.data[token];
            if (state >= 0) {
                const int32_t slot = state;
                destinations[hitCount++] = slot;
                int32_t& ordinal = scratch.hitOrdinalBySlot.data[slot];
                if (!buildUnion) {
                    ordinal = kProtected;
                } else if (ordinal == kUnvisited) {
                    ordinal = unionHitCount++;
                    output.unionHitSourceIds.data[ordinal] = token;
                    output.unionHitSlots.data[ordinal] = slot;
                    output.unionHitRefCounts.data[ordinal] = 1;
                    output.unionHitQueryMasks.data[ordinal] = 1 << query;
                } else {
                    ++output.unionHitRefCounts.data[ordinal];
                    output.unionHitQueryMasks.data[ordinal] |= 1 << query;
                }
                continue;
            }

            int32_t ordinal;
            if (state == -1) {
                ordinal = uniqueMissCount++;
                state = -2 - ordinal;
                output.uniqueMissSourceIds.data[ordinal] = token;
                if (output.uniqueMissQueryMasks.data != nullptr) {
                    output.uniqueMissQueryMasks.data[ordinal] = 1 << query;
                }
            } else {
                ordinal = -2 - state;
                if (output.uniqueMissQueryMasks.data != nullptr) {
                    output.uniqueMissQueryMasks.data[ordinal] |= 1 << query;
                }
            }
            destinations[kTopk - 1 - missCount++] = ordinal;
        }
        missCounts[query] = missCount;
        if (output.queryMissCounts.data != nullptr) {
            output.queryMissCounts.data[query] = missCount;
        }
    }

    for (int32_t ordinal = 0; ordinal < uniqueMissCount; ++ordinal) {
        const int32_t slot = AllocateSlot(input, scratch);
        const int32_t token = output.uniqueMissSourceIds.data[ordinal];
        scratch.hitOrdinalBySlot.data[slot] = kAllocated;
        scratch.slotOwner.data[slot] = token;
        input.tokenToSlot.data[token] = slot;
        output.uniqueMissDestinationSlots.data[ordinal] = slot;
    }

    for (int32_t query = 0; query < input.topkRows.rows; ++query) {
        int32_t* destinations = output.destinationSlots.Row(query);
        const int32_t begin = kTopk - missCounts[query];
        for (int32_t index = begin; index < kTopk; ++index) {
            destinations[index] = output.uniqueMissDestinationSlots.data[
                destinations[index]];
        }
    }

    if (buildUnion) {
        for (int32_t index = 0; index < unionHitCount; ++index) {
            scratch.hitOrdinalBySlot.data[
                output.unionHitSlots.data[index]] = kUnvisited;
        }
        *output.unionHitCount = unionHitCount;
    } else {
        for (int32_t query = 0; query < input.topkRows.rows; ++query) {
            const int32_t hitCount = kTopk - missCounts[query];
            const int32_t* destinations = output.destinationSlots.Row(query);
            for (int32_t index = 0; index < hitCount; ++index) {
                scratch.hitOrdinalBySlot.data[
                    destinations[index]] = kUnvisited;
            }
        }
    }
    for (int32_t index = 0; index < uniqueMissCount; ++index) {
        scratch.hitOrdinalBySlot.data[
            output.uniqueMissDestinationSlots.data[index]] = kUnvisited;
    }
    *output.uniqueMissCount = uniqueMissCount;
}

}  // namespace cpu_du_algorithm
