// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vllm_ascend::hisparse {
// SIMT kernels must reserve DCache space out of the UB capacity reported by
// GetCoreMemSize before declaring local memory via SetLocalMemorySize (the
// same pattern as k2q_csr / scatter_nd_update_sk on this target).
inline constexpr uint64_t kResolverDcacheReserveBytes = 32 * 1024;
// Host-side static upper bound: A5 reports 256 KiB of UB per AIV, minus the
// DCache reservation. Used only where the platform API is unavailable.
inline constexpr uint64_t kResolverMaxSimtUbBytes = 256 * 1024 - kResolverDcacheReserveBytes;
inline constexpr uint64_t kResolverDescriptorBytes = 512;

inline constexpr uint64_t resolver_simt_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverDcacheReserveBytes ?
        platform_ub_bytes - kResolverDcacheReserveBytes : 0;
}

constexpr uint64_t resolver_scratch_words(uint64_t hot, uint64_t hash_size) {
    const uint64_t tiles = (hot + 31) / 32;
    return (2 * hash_size + hot + 2 * tiles + 64 + 15) / 16 * 16;
}

constexpr uint64_t resolver_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return resolver_scratch_words(hot, hash_size) * sizeof(int32_t) + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t tiles = (hot + 31) / 32;
    const uint64_t fixed_words = hot + 2 * tiles + 64;
    const uint64_t available_words = (ub_budget - kResolverDescriptorBytes) / 64 * 16;
    const uint64_t max_hash_size = (available_words - fixed_words) / 2;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}

// arch22 kernels use TPipe buffers without the SIMT DCache reservation.
// Leave 16 KiB outside the resolver allocation.
inline constexpr uint64_t kResolverArch22ReserveBytes = 16 * 1024;
inline constexpr uint64_t kResolverArch22Tile = 256;
inline constexpr uint64_t kResolverArch22EmitTiles = 6;
inline constexpr uint64_t kResolverArch22MaxResidentColumns = 1024;

inline constexpr uint64_t resolver_arch22_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverArch22ReserveBytes ?
        platform_ub_bytes - kResolverArch22ReserveBytes : 0;
}

#if defined(__CCE_AICORE__)
#define HISPARSE_ARCH22_LAYOUT __aicore__ inline
#else
#define HISPARSE_ARCH22_LAYOUT constexpr
#endif

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_align(uint64_t bytes) {
    return (bytes + 31) / 32 * 32;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_order_bytes(uint64_t hot) {
    // The int16 LRU permutation stays live through emit. Reserve up to six
    // int32 tiles and one bit mask above it, capped at the old int32 layout
    // so geometry using the small-Hot fallback keeps its original limits.
    const uint64_t full = resolver_arch22_align(hot * sizeof(int32_t));
    const uint64_t emit = kResolverArch22EmitTiles * kResolverArch22Tile * sizeof(int32_t) +
                          kResolverArch22Tile / 8;
    const uint64_t packed = resolver_arch22_align(hot * sizeof(int16_t)) + emit;
    return packed < full ? packed : full;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return resolver_arch22_align(hash_size * sizeof(int32_t)) +
           resolver_arch22_align(hash_size * sizeof(int16_t)) +
           resolver_arch22_align(hot * sizeof(int32_t)) + resolver_arch22_order_bytes(hot) +
           2 * kResolverArch22Tile * sizeof(int32_t) + kResolverDescriptorBytes;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t lower = union_rows + 1;
    uint64_t upper = 1;
    while (upper <= union_rows) upper <<= 1;
    // The caller already validated that lower fits; keep the largest usable hash.
    while (lower < upper) {
        const uint64_t middle = (lower + upper + 1) / 2;
        if (resolver_arch22_scratch_bytes(hot, middle) <= ub_budget) {
            lower = middle;
        } else {
            upper = middle - 1;
        }
    }
    return lower;
}
#undef HISPARSE_ARCH22_LAYOUT
}  // namespace vllm_ascend::hisparse
