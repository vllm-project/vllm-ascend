#pragma once
#include "pipeline/layout.h"
#include "contract.h"

namespace copy_sfa_hisparse {
using copy_sfa_pipeline::Min;
using copy_sfa_pipeline::Max;
using copy_sfa_pipeline::QueryRange;

// Launch parameters are read-only. Mutable active-prefix state belongs to the
// per-core context below, never to the runtime-owned kernel argument block.
struct LaunchParameters {
    __gm__ bfloat16_t *query, *queryRope;
    int64_t queryTokenStride, ropeTokenStride;
    int32_t queryHeadStride, ropeHeadStride;
    __gm__ uint8_t *hbm, *dram;
    __gm__ int32_t *sourceTable, *residentTable, *hotTable;
    __gm__ int32_t *sources, *slots, *queryMisses, *queryEnds, *kvLengths, *firstFill;
    __gm__ int32_t *copySources, *copyDestinations, *copyCounts;
    __gm__ int32_t *physicalRows;
    __gm__ bfloat16_t* output;
    int64_t capacityBatch, capacityQueries, hbmBlocks, dramBlocks;
    int64_t sourceWidth, residentWidth, hotWidth, sourceStride, residentStride, hotStride;
    int64_t hbmPageStride, dramPageStride;
    int page, pageShift, residentNull;
    float scale;
};

struct Arguments : LaunchParameters {
    int64_t batch, queries;
    bool copyAll;
    __aicore__ inline explicit Arguments(const LaunchParameters& input)
        : LaunchParameters(input), batch(input.capacityBatch), queries(input.capacityQueries), copyAll(false) {}
};

// Every AIC/AIV reads the same device metadata, including on graph replay.
// Stop at the FIRST sentinel. Never inspect stale suffix metadata.
__aicore__ inline void SelectActivePrefix(Arguments& a) {
    int previous = 0, active = 0;
    a.copyAll = false;
    for (; active < a.batch; ++active) {
        int end = a.queryEnds[active];
        if (IsPadding(previous, end)) break;
        int copies = a.copyCounts[active], fill = a.firstFill[active];
        if (end <= previous || end > a.capacityQueries || end - previous > MaxRoutes ||
            a.kvLengths[active] < end - previous || copies < 0 || copies > CopyCapacity ||
            (fill != 0 && fill != 1)) { a.batch = 0; a.queries = 0; return; }
        a.copyAll = a.copyAll || copies > FusedCapacity;
        previous = end;
    }
    a.batch = active;
    a.queries = previous;
}
__aicore__ inline QueryRange Partition(const Arguments& a, int core) {
    int perCore = (a.queries + 31) / 32;
    int begin = Min(core * perCore, a.queries);
    return QueryRange(begin, Min(begin + perCore, a.queries));
}
__aicore__ inline int RequestOf(const Arguments& a, int query) {
    int lo = 0, hi = a.batch;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (a.queryEnds[mid] <= query) lo = mid + 1; else hi = mid;
    }
    return lo;
}
__aicore__ inline int ValidCount(const Arguments& a, int query, int) {
    // A resident entry may legitimately have dst=-1: only SOURCE defines validity.
    auto row = a.sources + int64_t(query) * TopKCapacity;
    if (row[TopKCapacity - 1] >= 0) return TopKCapacity;
    int lo = 0, hi = TopKCapacity;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (row[mid] < 0) hi = mid; else lo = mid + 1;
    }
    return lo;
}
__aicore__ inline int NextQuery(const Arguments& a, int begin, int end) {
    while (begin < end && ValidCount(a, begin, RequestOf(a, begin)) == 0) ++begin;
    return begin;
}
__aicore__ inline int64_t PhysicalRowOffset(const Arguments& a, int32_t row) {
    return int64_t(row >> a.pageShift) * a.hbmPageStride + int64_t(row & (a.page - 1)) * 656;
}
__aicore__ inline int64_t PhysicalCacheRows(const Arguments& a) { return a.hbmBlocks * a.page; }
__aicore__ inline int64_t CopyOffset(const Arguments& a, bool source, int request, int id) {
    int64_t width = source ? a.sourceWidth : a.hotWidth;
    if (id < 0 || (id >> a.pageShift) >= width) return -1;
    auto table = source ? a.sourceTable : a.hotTable;
    int64_t stride = source ? a.sourceStride : a.hotStride;
    int block = table[request * stride + (id >> a.pageShift)];
    // The configurable null applies ONLY to Resident. Source null remains zero.
    if (block < 0 || (source && block == 0) || block >= (source ? a.dramBlocks : a.hbmBlocks)) return -1;
    return int64_t(block) * (source ? a.dramPageStride : a.hbmPageStride) + int64_t(id & (a.page - 1)) * 656;
}
}
