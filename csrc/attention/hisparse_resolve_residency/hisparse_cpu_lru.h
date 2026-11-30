// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace vllm_ascend::hisparse {

// Shared by Sparse KV Offload and the HiSparse adapter. Both planners use
// oldest-first eviction, then append the newly assigned and previously hit
// slots in their original order.
template <typename Slot>
inline void publish_cpu_lru(Slot *lru, const Slot *evictable, int32_t evictable_count,
                            const Slot *hits, int32_t hit_count, int32_t misses)
{
    if (evictable_count) {
        lru = std::copy(evictable + misses, evictable + evictable_count, lru);
        lru = std::copy(evictable, evictable + misses, lru);
    }
    if (hit_count) std::copy(hits, hits + hit_count, lru);
}

template <typename T>
struct CpuLruRows {
    T *data = nullptr;
    int32_t rows = 0;
    int32_t width = 0;
    int64_t stride = 0;

    T *operator[](int32_t row) const { return data + row * stride; }
};

struct CpuLruBuffers {
    CpuLruRows<const int32_t> logical, hot_table, source, resident;
    const int32_t *requests = nullptr;
    const int32_t *states = nullptr;
    int32_t state_map_size = 0;
    const int32_t *valid_rows = nullptr;
    CpuLruRows<int32_t> tags, output, resolved, errors, attention;
    CpuLruRows<int16_t> lru;
    CpuLruRows<int32_t> counts, swap_host, swap_device;
    int32_t *swap_counts = nullptr;
    int32_t *int_mask = nullptr;
    uint8_t *byte_mask = nullptr;
    int64_t *stats = nullptr;
    int32_t host_rows = 0;
    int32_t hot_block = 0;
    int32_t source_block = 0;
    int32_t resident_block = 0;
    int32_t resident_null_block = 0;
    int32_t attention_stride = 0;
    int32_t union_rows = 0;
    int32_t attention_capacity = 0;
    bool overlap = false;
    int32_t num_threads = 1;
};

namespace cpu_lru_detail {

constexpr int32_t bitmap_suffix_words = 8;
constexpr int32_t bitmap_group_rows = 32;

struct RequestGroup {
    int32_t first;
    int32_t end;
    int32_t request;
    int32_t state;
};

struct ColdEntry {
    int32_t host;
    int32_t slot = -1;
    int32_t device = -1;
    int32_t references = 0;
    bool hit = false;
    bool published = false;
};

struct Scratch {
    std::vector<ColdEntry> entries;
    std::vector<int32_t> buckets, positions, logical_memo;
    std::vector<int16_t> evictable, hits;
    uint32_t hash_shift = 0;
    std::vector<uint16_t> dense_entries;
    int32_t dense_base = 0;
    int32_t dense_rows = 0;

    void begin_cold(int32_t capacity, const CpuLruBuffers &b, const int32_t *source) {
        if (dense_rows) {
            for (const auto &entry : entries) dense_entries[static_cast<size_t>(entry.host - dense_base)] = 0;
        }
        entries.clear();
        entries.reserve(capacity);
        dense_rows = 0;
        constexpr int32_t max_dense_rows = 1 << 18;
        if (source && b.source_block > 0 && b.host_rows > 0 &&
            capacity <= std::numeric_limits<uint16_t>::max()) {
            // The request can cover a tight range inside a much larger Host pool.
            const int32_t last_valid_page = (b.host_rows - 1) / b.source_block;
            int32_t first_page = last_valid_page;
            int32_t last_page = 0;
            for (int32_t col = 0; col < b.source.width; ++col) {
                const int32_t page = source[col];
                if (page <= 0 || page > last_valid_page) continue;
                first_page = std::min(first_page, page);
                last_page = std::max(last_page, page);
            }
            if (last_page) {
                const int32_t first = first_page * b.source_block;
                const int64_t end = std::min<int64_t>(
                    b.host_rows, (static_cast<int64_t>(last_page) + 1) * b.source_block);
                const size_t rows = static_cast<size_t>(end - first);
                if (rows <= static_cast<size_t>(max_dense_rows)) {
                    if (dense_entries.size() < rows) dense_entries.resize(rows);
                    dense_base = first;
                    dense_rows = static_cast<int32_t>(rows);
                    return;
                }
            }
        }
        uint32_t size = 1;
        hash_shift = 32;
        while (size < 2 * static_cast<uint32_t>(capacity)) {
            size *= 2;
            --hash_shift;
        }
        buckets.assign(size, -1);
    }

    int32_t lookup(int32_t host, bool insert = false) {
        if (dense_rows) {
            const uint32_t offset = static_cast<uint32_t>(host) - static_cast<uint32_t>(dense_base);
            if (offset >= static_cast<uint32_t>(dense_rows)) return -1;
            // Index+1 reserves zero for rows absent from this request's union.
            auto &bucket = dense_entries[offset];
            if (bucket) return bucket - 1;
            if (!insert) return -1;
            const int32_t index = static_cast<int32_t>(entries.size());
            entries.emplace_back(ColdEntry{host});
            bucket = static_cast<uint16_t>(index + 1);
            return index;
        }
        uint32_t i = (static_cast<uint32_t>(host) * 2654435761U) >> hash_shift;
        const uint32_t mask = buckets.size() - 1;
        for (; buckets[i] != -1; i = (i + 1) & mask) {
            if (entries[buckets[i]].host == host) return buckets[i];
        }
        if (!insert) return -1;
        const int32_t index = entries.size();
        entries.emplace_back(ColdEntry{host});
        buckets[i] = index;
        return index;
    }
};

inline int32_t translate_page(const int32_t *table, int32_t columns, int32_t token, int32_t block,
                              int32_t null_block)
{
    const int32_t column = block == 128 ? token >> 7 : token / block;
    if (!table || column >= columns) return -1;
    const int32_t page = table[column];
    if (page < 0 || page == null_block) return -1;
    const int32_t offset = block == 128 ? token & 127 : token % block;
    const int64_t physical = static_cast<int64_t>(page) * block + offset;
    return physical <= std::numeric_limits<int32_t>::max() ? physical : -1;
}

inline int32_t map_attention(const CpuLruBuffers &b, int32_t device)
{
    if (device < 0) return -1;
    const auto checked_position = [&b](int64_t position) {
        if (position > std::numeric_limits<int32_t>::max()) return -1;
        return b.attention_capacity && position >= b.attention_capacity ? -1 : static_cast<int32_t>(position);
    };
    if (b.hot_block == 128) {
        return checked_position(static_cast<int64_t>(device >> 7) * b.attention_stride + (device & 127));
    }
    return checked_position(static_cast<int64_t>(device / b.hot_block) * b.attention_stride + device % b.hot_block);
}

inline void clear_row(const CpuLruBuffers &b, int32_t row)
{
    const int32_t topk = b.logical.width;
    std::fill_n(b.output[row], topk, -1);
    std::fill_n(b.resolved[row], topk, -1);
    if (b.overlap && b.resolved.width != topk) {
        std::fill_n(b.resolved[row] + topk, bitmap_suffix_words, 0);
    }
    if (b.attention.data) std::fill_n(b.attention[row], topk, -1);
    if (b.counts.data) b.counts[row][0] = 0;
    if (b.swap_counts) b.swap_counts[row] = 0;
    if (b.int_mask) std::fill_n(b.int_mask + static_cast<int64_t>(row) * topk, topk, 0);
    if (b.byte_mask) std::fill_n(b.byte_mask + static_cast<int64_t>(row) * topk, topk, 0);
    std::fill_n(b.errors[row], b.errors.width, 0);
}

inline void fail_group(const CpuLruBuffers &b, const RequestGroup &group, int32_t reason)
{
    for (int32_t row = group.first; row < group.end; ++row) clear_row(b, row);
    b.errors[group.first][0] = reason;
}

inline bool build_lru(const CpuLruBuffers &b, const RequestGroup &group, Scratch &scratch)
{
    const int32_t hot = b.tags.width;
    const auto *tags = b.tags[group.state];
    const auto *lru = b.lru[group.state];
    scratch.hits.clear();
    scratch.evictable.clear();
    scratch.hits.reserve(hot);
    scratch.evictable.reserve(hot);
    for (int32_t i = 0; i < hot; ++i) {
        const int32_t slot = lru[i];
        if (slot < 0 || slot >= hot) return false;
        const int32_t entry = tags[slot] < 0 ? -1 : scratch.lookup(tags[slot]);
        if (entry < 0) {
            scratch.evictable.push_back(slot);
            continue;
        }
        auto &cached = scratch.entries[entry];
        if (!cached.hit || slot < cached.slot) cached.slot = slot;
        cached.hit = true;
        scratch.hits.push_back(slot);
    }
    return true;
}

inline void finish_group(const CpuLruBuffers &b, const RequestGroup &group, Scratch &scratch,
                         int32_t references)
{
    const int32_t topk = b.logical.width;
    const bool stage_repeated = b.overlap && b.swap_counts;
    int32_t refills = 0;
    if (references) {
        if (!build_lru(b, group, scratch)) {
            fail_group(b, group, -1);
            return;
        }
        const auto *hot_table = b.hot_table[group.request];
        int32_t misses = 0;
        for (auto &entry : scratch.entries) {
            if (!entry.hit) {
                if (static_cast<size_t>(misses) == scratch.evictable.size()) {
                    fail_group(b, group, -1);
                    return;
                }
                entry.slot = scratch.evictable[misses++];
            }
            entry.device = translate_page(hot_table, b.hot_table.width, entry.slot, b.hot_block, -1);
            if (entry.device < 0 || (b.overlap && !b.swap_counts && map_attention(b, entry.device) < 0)) {
                fail_group(b, group, -1);
                return;
            }
        }
        if (scratch.hits.size() + misses > static_cast<size_t>(b.union_rows)) {
            fail_group(b, group, scratch.hits.size() + misses);
            return;
        }
        for (auto &entry : scratch.entries) {
            if (entry.hit) continue;
            b.tags[group.state][entry.slot] = entry.host;
            if (b.swap_counts && (!b.overlap || (stage_repeated && entry.references > 1))) {
                const int32_t swap_row = group.first + refills / topk;
                const int32_t col = refills % topk;
                b.swap_host[swap_row][col] = entry.host;
                b.swap_device[swap_row][col] = entry.device;
                ++refills;
            }
        }
        publish_cpu_lru(b.lru[group.state], scratch.evictable.data(), scratch.evictable.size(),
                       scratch.hits.data(), scratch.hits.size(), misses);
        b.errors[group.first][1] = references - misses;
        b.errors[group.first][2] = misses;
    }
    const bool compact = b.attention_capacity != 0;
    const bool bitmap = b.overlap && b.resolved.width != topk;
    for (int32_t row = group.first; row < group.end; ++row) {
        int32_t count = 0;
        uint64_t segments = 0;
        int32_t *output = b.output[row];
        int32_t *plan = b.resolved[row];
        int32_t *mapped = b.attention.data ? b.attention[row] : nullptr;
        for (int32_t col = 0; col < topk; ++col) {
            int32_t signed_host = -1;
            const auto i = static_cast<int64_t>(row - group.first) * topk + col;
            ColdEntry *entry = references && scratch.positions[i] >= 0
                ? &scratch.entries[scratch.positions[i]] : nullptr;
            if (entry) output[col] = entry->device;
            const int32_t attention = mapped ? map_attention(b, output[col]) : -1;
            const bool has_cold = entry && !entry->hit;
            if (has_cold && attention >= 0 && b.overlap && !(stage_repeated && entry->references > 1)) {
                signed_host = entry->published ? -entry->host - 2 : entry->host;
            }
            if (has_cold && !entry->published) {
                const auto mask_pos = static_cast<int64_t>(row) * topk + col;
                if (b.int_mask) b.int_mask[mask_pos] = 1;
                if (b.byte_mask) b.byte_mask[mask_pos] = 1;
                if (!b.overlap || attention >= 0) entry->published = true;
            }
            if (compact) {
                if (attention < 0) continue;
                if (mapped) mapped[count] = attention;
                if (b.overlap) {
                    plan[count] = signed_host;
                    if (bitmap && signed_host != -1) segments |= uint64_t{1} << (count / bitmap_group_rows);
                }
                ++count;
            } else {
                if (mapped) mapped[col] = attention;
                count += output[col] >= 0;
            }
        }
        if (compact && mapped) std::fill(mapped + count, mapped + topk, -1);
        if (b.overlap) std::fill(plan + count, plan + topk, -1);
        if (bitmap) {
            plan[topk] = static_cast<int32_t>(segments);
            plan[topk + 1] = static_cast<int32_t>(segments >> 32);
            std::fill_n(plan + topk + 2, bitmap_suffix_words - 2, 0);
        }
        if (b.counts.data) b.counts[row][0] = count;
        if (b.swap_counts) b.swap_counts[row] = std::clamp(refills - (row - group.first) * topk, 0, topk);
    }
}

template <bool Memoize>
inline void resolve_group(const CpuLruBuffers &b, const RequestGroup &group, int32_t token_limit)
{
    const int32_t request = group.request;
    const int32_t state = group.state;
    for (int32_t row = group.first; row < group.end; ++row) clear_row(b, row);
    if (state < 0 || state >= b.tags.rows || request < 0 || request >= b.hot_table.rows) return;
    const auto *source = b.source.data && request < b.source.rows ? b.source[request] : nullptr;
    const auto *resident = b.source.data && b.resident.data && state < b.resident.rows ? b.resident[state] : nullptr;
    const int32_t topk = b.logical.width;
    int32_t references = 0;
    thread_local Scratch scratch;
    constexpr int32_t unseen = std::numeric_limits<int32_t>::min();
    if constexpr (Memoize) {
        scratch.logical_memo.assign(token_limit, unseen);
    }
    for (int32_t row = group.first; row < group.end; ++row) {
        const auto *logical = b.logical[row];
        auto *output = b.output[row];
        auto *resolved = b.resolved[row];
        for (int32_t col = 0; col < topk; ++col) {
            const int32_t token = logical[col];
            int32_t *memo = nullptr;
            if constexpr (Memoize) {
                if (token >= 0 && token < token_limit) memo = &scratch.logical_memo[token];
                if (memo && *memo != unseen) {
                    // Store physical resident rows as-is and cold union indices below -1.
                    const int32_t cached = *memo;
                    output[col] = std::max(cached, -1);
                    if (cached < -1) {
                        const int32_t entry = -cached - 2;
                        const int64_t position = static_cast<int64_t>(row - group.first) * topk + col;
                        ++references;
                        ++scratch.entries[entry].references;
                        scratch.positions[position] = entry;
                    }
                    continue;
                }
            }
            int32_t host = -1, device = -1;
            if (token >= 0) {
                if (resident) {
                    device = translate_page(resident, b.resident.width, token, b.resident_block,
                                            b.resident_null_block);
                }
                // The fused plan never uses a host row for a resident token.
                if (!b.overlap || device < 0) {
                    host = b.source.data
                        ? translate_page(source, b.source.width, token, b.source_block, 0) : token;
                    if (host >= b.host_rows) host = -1;
                }
            }
            if (!b.overlap) resolved[col] = host;
            output[col] = device;
            if (device >= 0 || host < 0) {
                if constexpr (Memoize) {
                    if (memo) *memo = device;
                }
                continue;
            }
            if (references++ == 0) {
                // Entirely resident groups avoid hash construction, scanning
                // and updating the shared Hot/LRU state.
                scratch.begin_cold(b.union_rows + 1, b, source);
                scratch.positions.assign(static_cast<size_t>(group.end - group.first) * topk, -1);
            }
            const int32_t entry = scratch.lookup(host, true);
            if (scratch.entries.size() > static_cast<size_t>(b.union_rows)) {
                fail_group(b, group, scratch.entries.size());
                return;
            }
            const int64_t position = static_cast<int64_t>(row - group.first) * topk + col;
            ++scratch.entries[entry].references;
            scratch.positions[position] = entry;
            if constexpr (Memoize) {
                if (memo) *memo = -entry - 2;
            }
        }
    }
    finish_group(b, group, scratch, references);
}

inline void resolve_group(const CpuLruBuffers &b, const RequestGroup &group)
{
    constexpr int64_t max_memo_tokens = 1 << 16;
    const int64_t source_tokens = static_cast<int64_t>(b.source.width) * b.source_block;
    // A padded page table can exceed the scratch budget. Tokens outside the memoized prefix use the usual lookup.
    const int64_t token_limit = std::min(source_tokens, max_memo_tokens);
    if (b.overlap && b.attention_capacity > 0 && group.end - group.first > 1 && b.source.data &&
        group.request >= 0 && group.request < b.source.rows && token_limit > 0) {
        resolve_group<true>(b, group, static_cast<int32_t>(token_limit));
    } else {
        resolve_group<false>(b, group, 0);
    }
}

} // namespace cpu_lru_detail

inline void run_cpu_lru(const CpuLruBuffers &b)
{
    using namespace cpu_lru_detail;
    const int32_t rows = b.logical.rows;
    const int32_t valid_rows = b.valid_rows ? std::clamp(*b.valid_rows, 0, rows) : rows;
    // Only disjoint state rows can be planned in parallel. The input ABI
    // already groups query rows by request; padding never owns a state.
    thread_local std::vector<RequestGroup> groups;
    groups.clear();
    bool shared_state = false;
    for (int32_t first = 0; first < valid_rows;) {
        const int32_t request = b.requests ? b.requests[first] : first;
        const int32_t state = b.states
            ? request >= 0 && request < b.state_map_size ? b.states[request] : -1 : request;
        int32_t end = first + 1;
        while (b.requests && end < valid_rows && b.requests[end] == request) ++end;
        if (state >= 0) {
            for (const auto &group : groups) shared_state |= group.state == state;
        }
        groups.push_back({first, end, request, state});
        first = end;
    }
    const auto *requests = groups.data();
    const int32_t count = groups.size();
    const int32_t threads = shared_state ? 1 : std::min(b.num_threads, count);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threads > 1) num_threads(std::max(threads, 1))
#else
    (void)threads;
#endif
    for (int32_t i = 0; i < count; ++i) {
        try {
            resolve_group(b, requests[i]);
        } catch (...) {
            fail_group(b, requests[i], -1);
        }
    }
    for (int32_t row = valid_rows; row < rows; ++row) clear_row(b, row);
    if (b.stats) {
        b.stats[0] = b.stats[1] = 0;
        for (int32_t row = 0; row < valid_rows; ++row) {
            b.stats[0] += b.errors[row][1];
            b.stats[1] += b.errors[row][2];
        }
    }
}

} // namespace vllm_ascend::hisparse
