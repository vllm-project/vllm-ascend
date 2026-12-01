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

// arch22 kernels use scalar UB storage without the SIMT DCache reservation; the
// runtime reserve is 16 KiB. Tags are scanned in physical order, with a
// per-slot hit bitmap. The update tile consumes the remaining UB after all
// other buffers; its minimum also covers the resident-page fast path.
inline constexpr uint64_t kResolverArch22ReserveBytes = 16 * 1024;

inline constexpr uint64_t resolver_arch22_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverArch22ReserveBytes ?
        platform_ub_bytes - kResolverArch22ReserveBytes : 0;
}

// Retain PR #22666's full-row layout for decode shapes that fit the UB.
constexpr uint64_t resolver_arch22_full_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    const uint64_t hash_bytes = (hash_size * sizeof(int32_t) + 63) / 64 * 64;
    const uint64_t hot_bytes = (hot * sizeof(int32_t) + 63) / 64 * 64;
    return 2 * hash_bytes + 2 * hot_bytes + 512 * sizeof(int32_t) + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_arch22_full_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t hot_bytes = (hot * sizeof(int32_t) + 63) / 64 * 64;
    const uint64_t fixed_bytes = 2 * hot_bytes + 512 * sizeof(int32_t) + kResolverDescriptorBytes;
    if (ub_budget <= fixed_bytes) return 0;
    const uint64_t max_hash_size = (ub_budget - fixed_bytes) / 128 * 16;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}

constexpr uint64_t resolver_arch22_tag_words(uint64_t hot) {
    return hot < 2048 ? hot : 2048;
}

constexpr uint64_t resolver_align64(uint64_t bytes) {
    return (bytes + 63) / 64 * 64;
}

constexpr uint64_t resolver_arch22_bitmap_words(uint64_t hot) {
    return (hot + 31) / 32;
}

constexpr uint64_t resolver_arch22_fixed_bytes(uint64_t hot, uint64_t hash_size) {
    // Align each TPipe allocation separately, not only their final sum.
    return 2 * resolver_align64(hash_size * sizeof(int32_t)) +
        resolver_align64(hot * sizeof(int32_t)) +
        resolver_align64(resolver_arch22_bitmap_words(hot) * sizeof(uint32_t)) +
        resolver_align64(512 * sizeof(int32_t)) + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_arch22_scratch_words(uint64_t hot, uint64_t hash_size) {
    return (resolver_arch22_fixed_bytes(hot, hash_size) - kResolverDescriptorBytes +
        resolver_align64(resolver_arch22_tag_words(hot) * sizeof(int32_t))) / sizeof(int32_t);
}

constexpr uint64_t resolver_arch22_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    const uint64_t streamed = resolver_arch22_scratch_words(hot, hash_size) * sizeof(int32_t) + kResolverDescriptorBytes;
    const uint64_t full = resolver_arch22_full_scratch_bytes(hot, hash_size);
    return full < streamed ? full : streamed;
}

constexpr uint64_t resolver_arch22_tag_capacity(uint64_t hot, uint64_t hash_size, uint64_t ub_budget) {
    if (resolver_arch22_full_scratch_bytes(hot, hash_size) <= ub_budget) return hot;
    const uint64_t fixed = resolver_arch22_fixed_bytes(hot, hash_size);
    if (ub_budget <= fixed) return 0;
    const uint64_t words = (ub_budget - fixed) / 64 * 16;
    return words < hot ? words : hot;
}

constexpr uint64_t resolver_arch22_update_tag_capacity(uint64_t hot, uint64_t hash_size, uint64_t ub_budget) {
    if (resolver_arch22_full_scratch_bytes(hot, hash_size) <= ub_budget) return hot;
    // The hit bitmap dies after the LRU walk. Its adjacent storage becomes
    // part of the tag-update tile, so updates use all remaining UB as well.
    const uint64_t scan = resolver_align64(resolver_arch22_tag_capacity(hot, hash_size, ub_budget) * sizeof(int32_t));
    const uint64_t bitmap = resolver_align64(resolver_arch22_bitmap_words(hot) * sizeof(uint32_t));
    const uint64_t words = (scan + bitmap) / sizeof(int32_t);
    return words < hot ? words : hot;
}

constexpr uint64_t resolver_arch22_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    if (resolver_arch22_full_scratch_bytes(hot, union_rows + 1) <= ub_budget) {
        return resolver_arch22_full_hash_capacity(hot, union_rows, ub_budget);
    }
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t fixed = resolver_arch22_fixed_bytes(hot, 0) +
        resolver_align64(resolver_arch22_tag_words(hot) * sizeof(int32_t));
    if (ub_budget <= fixed) return 0;
    // Two equally sized, separately aligned key/value buffers.
    const uint64_t max_hash_size = (ub_budget - fixed) / 128 * 16;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}
}  // namespace vllm_ascend::hisparse
