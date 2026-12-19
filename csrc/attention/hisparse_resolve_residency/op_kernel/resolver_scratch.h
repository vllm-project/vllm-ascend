// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vllm_ascend::hisparse {
// Each partition has 16 metadata words. Five are already used for counts and status.
inline constexpr int32_t kMaxBoundaryAge = 16 - 5;
inline constexpr int32_t kBoundaryStride = 16;  // int16 suffix lengths in one DMA block

// A per-request int32 pending counter occupies one DMA block.
inline constexpr int32_t kPendingAgeStride = 8;

// Only the cooperative arch22 resolver maintains age boundaries.
constexpr bool resolver_supports_coop_hot(bool arch22, int64_t hot) {
    return arch22 && hot >= 512 && hot % 512 == 0 && hot <= 32766;
}

constexpr bool valid_age_options(bool with_age, bool with_pending, int64_t probation_age) {
    return with_age == with_pending && probation_age >= 0 &&
           probation_age <= (with_age ? kMaxBoundaryAge : INT16_MAX);
}

constexpr bool valid_age_shapes(int64_t states, int64_t age_rows, int64_t age_width,
                                int64_t pending_rows, int64_t pending_width) {
    return age_rows == states && age_width == kBoundaryStride &&
           pending_rows == states && pending_width == kPendingAgeStride;
}

// SIMT kernels must reserve DCache space out of the UB capacity reported by
// GetCoreMemSize before declaring local memory via SetLocalMemorySize (the
// same pattern as scatter_nd_update_sk on this target).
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

// arch22 kernels use scalar/vector UB storage without the SIMT DCache
// reservation; the runtime reserve is 16 KiB. Hot tags are streamed from GM
// into a 1-bit hit bitmap instead of keeping a full hot-tag row resident in UB,
// and hash values plus the LRU permutation store int16 slot IDs. Keeping 10
// tiles of vector scratch above the permutation preserves vectorized union,
// and emit while fitting MTP7+ (hot >= 16384) inside 176 KiB UB.
inline constexpr uint64_t kResolverArch22ReserveBytes = 16 * 1024;
inline constexpr uint64_t kResolverArch22Tile = 256;
inline constexpr uint64_t kResolverArch22MinResidentHot = 3072;
inline constexpr uint64_t kResolverArch22MaxResidentColumns = 2048;
inline constexpr uint64_t kResolverArch22OrderScratchWords = 10 * kResolverArch22Tile;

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

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_perm_words(uint64_t hot) {
    return (hot + 15) / 16 * 8;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_order_words(uint64_t hot, bool with_age = false) {
    if (with_age) return hot > 9216 ? hot : 9216;
    return resolver_arch22_perm_words(hot) + kResolverArch22OrderScratchWords;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_order_bytes(uint64_t hot, bool with_age = false) {
    return resolver_arch22_order_words(hot, with_age) * sizeof(int32_t);
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_values_bytes(uint64_t hot, uint64_t hash_size) {
    const uint64_t resident_cols = hash_size < kResolverArch22MaxResidentColumns
        ? hash_size : kResolverArch22MaxResidentColumns;
    const uint64_t slots_bytes = hash_size * sizeof(int16_t);
    const uint64_t resident_bytes = hot >= kResolverArch22MinResidentHot
        ? resident_cols * sizeof(int32_t) : 0;
    return resolver_arch22_align(slots_bytes > resident_bytes ? slots_bytes : resident_bytes);
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_scratch_bytes(uint64_t hot, uint64_t hash_size,
                                                        bool with_age = false) {
    return resolver_arch22_align(hash_size * sizeof(int32_t)) +
           resolver_arch22_values_bytes(hot, hash_size) +
           resolver_arch22_order_bytes(hot, with_age) +
           2 * kResolverArch22Tile * sizeof(int32_t) +
           kResolverDescriptorBytes;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_hash_capacity(uint64_t hot, uint64_t union_rows,
                                                        uint64_t ub_budget, bool with_age = false) {
    uint64_t lower = union_rows + 1;
    uint64_t upper = 1;
    while (upper <= union_rows) upper <<= 1;
    // Grow power-of-2 hash table up to 16384 when UB easily allows it while
    // keeping >= 36 KiB extra scratch for 512/1024-wide vectorized kernels.
    // Eliminates 50% load-factor collisions on small-union shapes (e.g. MTP0/draft).
    constexpr uint64_t kPreferredExtraBytes = 36 * 1024;
    constexpr uint64_t kMaxAutoPow2Hash = 16384;
    while (upper < kMaxAutoPow2Hash &&
           resolver_arch22_scratch_bytes(hot, upper << 1, with_age) + kPreferredExtraBytes <= ub_budget) {
        upper <<= 1;
    }
    // A small union can stop at 8192 even when a non-power-of-two
    // capacity covering the full Hot row and 36 KiB of vector scratch fits.
    if (with_age && upper < hot && hot <= kMaxAutoPow2Hash &&
        resolver_arch22_scratch_bytes(hot, hot, true) + kPreferredExtraBytes <= ub_budget) {
        upper = kMaxAutoPow2Hash;
    }
    // Preserve vector scratch when the union and the age worker's full slot
    // partition both fit. Otherwise retain the ordinary single-group capacity.
    if (with_age && upper >= hot && upper >= 8192) {
        const uint64_t minimum = lower > hot ? lower : hot;
        if (resolver_arch22_scratch_bytes(hot, minimum, true) + kPreferredExtraBytes <= ub_budget) {
            ub_budget -= kPreferredExtraBytes;
        }
    }
    // The caller already validated that lower fits; keep the largest usable hash.
    while (lower < upper) {
        const uint64_t middle = (lower + upper + 1) / 2;
        if (resolver_arch22_scratch_bytes(hot, middle, with_age) <= ub_budget) {
            lower = middle;
        } else {
            upper = middle - 1;
        }
    }
    return lower;
}
#undef HISPARSE_ARCH22_LAYOUT
}  // namespace vllm_ascend::hisparse
