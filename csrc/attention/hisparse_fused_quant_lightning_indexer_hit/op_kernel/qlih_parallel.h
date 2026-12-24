#pragma once
#include "qli_v2_contract.h"
#ifndef QLIH_HOST_TEST
#include "qli_v2_sync.h"
#include "simt_api/device_atomic_functions.h"
#endif

namespace qlih {
constexpr int LANES = 512;
constexpr int WARP = 32;
constexpr int WARPS = LANES / WARP;
constexpr int CAP = TOPK * MAX_ROUTES;
constexpr int PLAN = 32768;
constexpr int BIT_WORDS = PLAN / 32;
constexpr int EMPTY = -2147483647 - 1;

// Exclusive block sum. The caller owns at least WARPS+1 UB words. A final
// barrier allows the next scan to reuse these words immediately.
__simt_callee__ inline int Prefix(int value, __ubuf__ int *sums, int &total)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int sum = value;
    for (int d = 1; d < WARP; d <<= 1) {
        int left = asc_shfl_up(sum, d, WARP);
        if (lane >= d) sum += left;
    }
    if (lane == WARP - 1) sums[warp] = sum;
    asc_syncthreads();
    if (!warp) {
        int part = lane < WARPS ? sums[lane] : 0;
        for (int d = 1; d < WARP; d <<= 1) {
            int left = asc_shfl_up(part, d, WARP);
            if (lane >= d) part += left;
        }
        if (lane < WARPS) sums[lane] = part;
    }
    asc_syncthreads();
    total = sums[WARPS - 1];
    const int result = sum - value + (warp ? sums[warp - 1] : 0);
    asc_syncthreads();
    return result;
}

__simt_callee__ inline int LowerBound(__ubuf__ const int *keys, int n, int x)
{
    int lo = 0;
    while (lo < n) {
        int mid = (lo + n) >> 1;
        if (keys[mid] < x) lo = mid + 1;
        else n = mid;
    }
    return lo;
}

// One warp per consecutive 32 columns. Each mask is scanned just once.
__simt_callee__ inline int ScanMasks(__ubuf__ uint32_t *masks,
                                    __ubuf__ int *offsets, int words, __ubuf__ int *sums)
{
    int tid = threadIdx.x;
    int total = 0;
    if (words <= 2 * WARP) {
        // Classify and FE candidate filtering need at most 64 bitmap
        // words. One warp handles pairs, with one block-wide join.
        if (tid < WARP) {
            const int i = tid * 2;
            int a = i < words ? __popc(masks[i]) : 0;
            int b = i + 1 < words ? __popc(masks[i + 1]) : 0;
            int sum = a + b;
            for (int d = 1; d < WARP; d <<= 1) {
                int left = asc_shfl_up(sum, d, WARP);
                if (tid >= d) sum += left;
            }
            if (i < words) offsets[i] = sum - a - b;
            if (i + 1 < words) offsets[i + 1] = sum - b;
            if (tid == WARP - 1) sums[0] = sum;
        }
        asc_syncthreads();
        total = sums[0];
        asc_syncthreads();
        return total;
    }
    int n = tid < words ? __popc(masks[tid]) : 0;
    int before = Prefix(n, sums, total);
    if (tid < words) offsets[tid] = before;
    asc_syncthreads();
    return total;
}

__simt_callee__ inline int MaskRank(__ubuf__ const uint32_t *masks, __ubuf__ const int *offsets, int i)
{
    uint32_t bit = 1U << (i & 31);
    return offsets[i >> 5] + __popc(masks[i >> 5] & (bit - 1U));
}
} // namespace qlih
