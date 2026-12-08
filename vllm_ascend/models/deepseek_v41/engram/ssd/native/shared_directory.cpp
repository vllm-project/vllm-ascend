// SPDX-License-Identifier: Apache-2.0
// Node-local shared DDR row directory and single-owner wait-all miss transport.
// Only fixed-width data and process-shared mutexes live in the mapped region.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "ssd_fill.h"

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using Clock = std::chrono::steady_clock;
constexpr int kLayers = 2;
constexpr int kShards = 32;
constexpr int kShardCount = kLayers * kShards;
constexpr u32 kVersion = 1;
constexpr u32 kPosted = 1, kDone = 2, kWriting = 3;
constexpr u32 kNoSlot = UINT32_MAX;

struct alignas(128) Header {
    u32 version, regular, width, banks, peers;
    u32 failure, stop, posted, completed;
};
struct alignas(128) Shard {
    pthread_mutex_t mutex;
    u32 cursor;
};
struct alignas(64) Lane {
    u64 generation;
    u32 window, state, reads, count, wants_prefetch;
};
struct Entry { u32 tag, slot; };  // tag 0 is empty, all other tags are packed row + 1
struct Meta { u32 tag, refs, ready; };
struct Read { u32 row, slot; };
struct Item { u32 row, hash, slot, first, miss; };
static_assert(sizeof(Header) == 128 && sizeof(Shard) == 128 && sizeof(Lane) == 64);
static_assert(sizeof(Entry) == 8 && sizeof(Meta) == 12 && sizeof(Read) == 8 && sizeof(Item) == 20);

u32 load(const u32* address) { return __atomic_load_n(address, __ATOMIC_ACQUIRE); }
void store(u32* address, u32 value) { __atomic_store_n(address, value, __ATOMIC_RELEASE); }
void signal(u32* word) {
    __atomic_add_fetch(word, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, word, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
}
int wait_word(u32* word, u32 old, const Clock::time_point* deadline) {
    timespec ts{};
    if (deadline) {
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(*deadline - Clock::now()).count();
        if (ns <= 0) return ETIMEDOUT;
        ts = {ns / 1000000000, ns % 1000000000};
    }
    int rc = syscall(SYS_futex, word, FUTEX_WAIT, old, deadline ? &ts : nullptr, nullptr, 0);
    return rc == 0 || errno == EINTR || errno == EAGAIN ? 0 : errno;
}
u32 mix(u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    return x ^ (x >> 16);
}
size_t mapping_bytes(int regular, int width, int banks, int peers) {
    if (regular < kShardCount || regular % kShardCount || width <= 0 || banks < 1 || banks > 2 || peers <= 0)
        return 0;
    size_t lanes = size_t(kLayers) * banks * peers;
    if (lanes * width + regular > INT_MAX) return 0;
    return sizeof(Header) + kShardCount * sizeof(Shard) + lanes * sizeof(Lane)
           + regular * (2 * sizeof(Entry) + sizeof(Meta)) + lanes * width * sizeof(Read);
}

struct Work {
    std::vector<int> table, inverse;
    std::vector<u32> order;
    std::vector<Item> items;
    std::vector<Read> reads;
    std::array<u32, kShards + 1> ends{};
    u32 unique = 0, read_count = 0;

    explicit Work(int width) : table(2 * size_t(width)), inverse(width), order(width), items(width), reads(width) {}

    void dedup(const int* rows, int n) {
        unique = read_count = 0;
        ends.fill(0);
        const u32 buckets = 2u * n;
        std::fill_n(table.begin(), buckets, -1);
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0) {
                inverse[i] = -1;
                continue;
            }
            const u32 row = rows[i], hash = mix(row);
            u32 pos = hash % buckets;
            while (table[pos] >= 0 && items[table[pos]].row != row)
                if (++pos == buckets) pos = 0;
            if (table[pos] < 0) {
                table[pos] = unique;
                items[unique++] = {row, hash, kNoSlot, static_cast<u32>(i), 0};
                ++ends[1 + (hash >> 27)];
            }
            inverse[i] = table[pos];
        }
        for (int s = 0; s < kShards; ++s) ends[s + 1] += ends[s];
        auto cursor = ends;
        for (u32 i = 0; i < unique; ++i) order[cursor[items[i].hash >> 27]++] = i;
    }
};

struct View {
    Header* h;
    Shard* shards;
    Lane* lanes;
    Entry* index;
    Meta* meta;
    Read* messages;
    u32 regular, width, banks, peers, per_shard, rank;
    std::vector<Work> work;
    // Only the owner's dispatch thread needs merged IDs and destinations.
    std::vector<u64> merged_rows;
    std::vector<int> merged_slots;
    u64 counts[kLayers][2]{};

    View(void* memory, int r, int w, int b, int p, int local_rank)
        : h(static_cast<Header*>(memory)), regular(r), width(w), banks(b), peers(p),
          per_shard(r / kShardCount), rank(local_rank),
          merged_rows(local_rank == 0 ? size_t(p) * w : 0), merged_slots(merged_rows.size()) {
        shards = reinterpret_cast<Shard*>(h + 1);
        lanes = reinterpret_cast<Lane*>(shards + kShardCount);
        index = reinterpret_cast<Entry*>(lanes + kLayers * banks * peers);
        meta = reinterpret_cast<Meta*>(index + size_t(2) * regular);
        messages = reinterpret_cast<Read*>(meta + regular);
        work.reserve(kLayers * banks);
        for (u32 i = 0; i < kLayers * banks; ++i) work.emplace_back(w);
    }
    int fail(int rc) {
        u32 healthy = 0;
        __atomic_compare_exchange_n(&h->failure, &healthy, static_cast<u32>(rc), false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        signal(&h->posted);
        signal(&h->completed);
        return load(&h->failure);
    }
    int status() const {
        int rc = load(&h->failure);
        return rc ? rc : (load(&h->stop) ? ESHUTDOWN : 0);
    }
    // A crashed holder poisons the session. Never consume a partially edited table.
    int lock(Shard& shard) {
        timespec deadline{};
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += 120;
        int rc = pthread_mutex_timedlock(&shard.mutex, &deadline);
        if (rc == EOWNERDEAD) {
            fail(rc);
            pthread_mutex_consistent(&shard.mutex);
            pthread_mutex_unlock(&shard.mutex);
        }
        return rc ? fail(rc) : 0;
    }
    u32 lane_id(u32 channel, u32 layer, u32 peer) const {
        return (channel * kLayers + layer) * peers + peer;
    }
    u32 next_pos(u32 pos) const { return pos + 1 == 2 * per_shard ? 0 : pos + 1; }
    u32 find(const Entry* table, u32 tag, u32 hash) const {
        u32 pos = hash % (2 * per_shard);
        while (table[pos].tag && table[pos].tag != tag) pos = next_pos(pos);
        return pos;
    }
    void erase(Entry* table, u32 tag) const {
        const u32 size = 2 * per_shard;
        u32 hole = find(table, tag, mix(tag - 1));
        // Backward-shift deletion preserves probe chains without tombstones.
        for (u32 pos = next_pos(hole); table[pos].tag; pos = next_pos(pos)) {
            const u32 home = mix(table[pos].tag - 1) % size;
            if ((pos + size - home) % size > (hole + size - home) % size) {
                table[hole] = table[pos];
                hole = pos;
            }
        }
        table[hole] = {};
    }
    void reserve_shard(Work& w, u32 layer, u32 s, u32 scratch, int* stats) {
        const u32 sh = layer * kShards + s, base = sh * per_shard;
        auto* table = index + 2 * size_t(base);
        auto& cursor = shards[sh].cursor;
        // Pin all hits before selecting victims, including hits late in the query.
        for (u32 i = w.ends[s]; i < w.ends[s + 1]; ++i) {
            Item& item = w.items[w.order[i]];
            const Entry e = table[find(table, item.row + 1, item.hash)];
            if (e.tag) {
                item.slot = e.slot;
                ++meta[e.slot].refs;
                if (!load(&meta[e.slot].ready)) ++stats[1];
            }
        }
        u32 scanned = 0;
        for (u32 i = w.ends[s]; i < w.ends[s + 1]; ++i) {
            Item& item = w.items[w.order[i]];
            if (item.slot != kNoSlot) continue;
            item.miss = 1;
            ++stats[0];
            while (scanned < per_shard && meta[base + cursor].refs) {
                cursor = (cursor + 1) % per_shard;
                ++scanned;
            }
            if (scanned == per_shard) {
                item.slot = scratch + item.first;
                ++stats[3];
                continue;
            }
            item.slot = base + cursor;
            cursor = (cursor + 1) % per_shard;
            ++scanned;
            Meta& m = meta[item.slot];
            if (m.tag) {
                erase(table, m.tag);
                ++stats[2];
            }
            m.tag = item.row + 1;
            m.refs = 1;
            store(&m.ready, 0);
            table[find(table, m.tag, item.hash)] = {m.tag, item.slot};
        }
    }
};
}  // namespace

extern "C" size_t sd_bytes(int r, int w, int b, int p) { return mapping_bytes(r, w, b, p); }

extern "C" int sd_attach(void* memory, size_t bytes, int r, int w, int b, int p, int rank,
                         int initialize, void** handle) {
    if (!memory || !bytes || bytes != mapping_bytes(r, w, b, p) || rank < 0 || rank >= p) return EINVAL;
    View* v;
    try {
        v = new View(memory, r, w, b, p, rank);
    } catch (const std::bad_alloc&) {
        return ENOMEM;
    }
    Header& h = *v->h;
    int rc = 0;
    if (initialize) {
        // The owner receives a newly allocated zero-filled file and initializes
        // control objects before distributing the name to other processes.
        pthread_mutexattr_t attr;
        rc = pthread_mutexattr_init(&attr);
        if (!rc) {
            rc = pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
            if (!rc) rc = pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
            for (int i = 0; !rc && i < kShardCount; ++i) rc = pthread_mutex_init(&v->shards[i].mutex, &attr);
            pthread_mutexattr_destroy(&attr);
        }
        h.regular = r; h.width = w; h.banks = b; h.peers = p;
        if (!rc) store(&h.version, kVersion);
    } else if (load(&h.version) != kVersion || h.regular != v->regular || h.width != v->width
               || h.banks != v->banks || h.peers != v->peers) {
        rc = EINVAL;
    }
    if (rc) delete v;
    else *handle = v;
    return rc;
}
extern "C" void sd_detach(View* v) { delete v; }
extern "C" void sd_fail(View* v, int error) { v->fail(error ? error : ECANCELED); }
extern "C" void sd_stop(View* v) {
    store(&v->h->stop, 1);
    signal(&v->h->posted);
    signal(&v->h->completed);
}
extern "C" int sd_reserve(View* v, u32 bank, u32 layer, const int* rows, int n, int* slots,
                          int full, int64_t lo, int64_t hi, int* stats) {
    if (bank >= v->banks || layer >= kLayers || n < 0 || u32(n) > v->width) return EINVAL;
    if (int rc = v->status()) return rc;
    for (int i = 0; i < n; ++i)
        if (rows[i] >= 0 && (rows[i] < lo || rows[i] >= hi)) return ERANGE;
    Work& w = v->work[bank * kLayers + layer];
    w.dedup(rows, n);
    std::fill_n(stats, 5, 0);
    const u32 scratch = v->regular + v->lane_id(bank, layer, v->rank) * v->width;
    for (u32 j = 0; j < kShards; ++j) {
        const u32 s = (j + v->rank * 7) % kShards;
        if (w.ends[s] == w.ends[s + 1]) continue;
        Shard& shard = v->shards[layer * kShards + s];
        if (int rc = v->lock(shard)) return rc;
        v->reserve_shard(w, layer, s, scratch, stats);
        pthread_mutex_unlock(&shard.mutex);
    }
    for (int i = 0; i < n; ++i) {
        if (w.inverse[i] < 0) {
            slots[i] = -1;
            continue;
        }
        const Item& item = w.items[w.inverse[i]];
        slots[i] = item.slot;
        bool insert = item.miss && item.first == static_cast<u32>(i);
        if (insert || full) w.reads[w.read_count++] = {item.row, insert ? item.slot : scratch + i};
    }
    stats[4] = w.read_count;
    return 0;
}
extern "C" int sd_publish(View* v, u32 bank, u32 layer, u32 channel, u64 generation, u32 window,
                          int* plan, u32 timeout_ms) {
    if (bank >= v->banks || layer >= kLayers || channel >= v->banks) return EINVAL;
    if (int rc = v->status()) return rc;
    Work& w = v->work[bank * kLayers + layer];
    u32 id = v->lane_id(channel, layer, v->rank);
    Lane& lane = v->lanes[id];
    u32 idle = 0;
    if (!__atomic_compare_exchange_n(&lane.state, &idle, kWriting, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return v->fail(EBUSY);
    if (generation < lane.generation || (generation == lane.generation && window <= lane.window))
        return v->fail(EPROTO);
    lane.generation = generation;
    lane.window = window;
    lane.reads = w.read_count;
    lane.count = plan[0];
    lane.wants_prefetch = plan[1];
    std::copy_n(w.reads.begin(), w.read_count, v->messages + size_t(id) * v->width);
    store(&lane.state, kPosted);
    signal(&v->h->posted);
    auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    u32 checked = 0;
    for (;;) {
        u32 seq = load(&v->h->completed);
        if (int rc = load(&v->h->failure)) return rc;
        if (load(&lane.state) == kDone) {
            // A joined reservation can originate on another concurrently active
            // channel. Its publisher must finish before this UVA reader starts.
            while (checked < w.unique) {
                const u32 slot = w.items[checked].slot;
                if (slot < v->regular && !load(&v->meta[slot].ready)) break;
                ++checked;
            }
            if (checked == w.unique) break;
        }
        if (load(&v->h->stop)) return ESHUTDOWN;
        if (int rc = wait_word(&v->h->completed, seq, &deadline)) return v->fail(rc);
    }
    plan[0] = lane.count;
    plan[1] = lane.wants_prefetch;
    store(&lane.state, 0);
    return 0;
}
extern "C" int sd_retire(View* v, u32 bank, u32 layer) {
    if (bank >= v->banks || layer >= kLayers) return EINVAL;
    if (v->status()) return 0;  // poisoned sessions never recycle their slots
    Work& w = v->work[bank * kLayers + layer];
    for (u32 s = 0; s < kShards; ++s) {
        if (w.ends[s] == w.ends[s + 1]) continue;
        Shard& shard = v->shards[layer * kShards + s];
        if (int rc = v->lock(shard)) return rc;
        bool corrupt = false;
        for (u32 i = w.ends[s]; i < w.ends[s + 1]; ++i) {
            const Item& item = w.items[w.order[i]];
            if (item.slot >= v->regular) continue;
            Meta& m = v->meta[item.slot];
            if (m.tag != item.row + 1 || !m.refs) corrupt = true;
            else --m.refs;
        }
        pthread_mutex_unlock(&shard.mutex);
        if (corrupt) return v->fail(EPROTO);
    }
    return 0;
}

// The sole reader copies one complete same-channel/layer/generation/window
// into process-local arrays. An empty contribution participates identically.
static int sd_next(View* v, int* batch) {
    for (;;) {
        u32 seq = load(&v->h->posted);
        if (int rc = v->status()) return rc;
        for (u32 group = 0; group < v->banks * kLayers; ++group) {
            const u32 base = group * v->peers;
            Lane& first = v->lanes[base];
            if (load(&first.state) != kPosted) continue;
            u32 ready = 1, count = first.count, wants = first.wants_prefetch;
            for (u32 i = 1; i < v->peers; ++i) {
                Lane& l = v->lanes[base + i];
                if (load(&l.state) != kPosted) continue;
                if (l.generation != first.generation || l.window != first.window) return v->fail(EPROTO);
                ++ready;
                count = std::max(count, l.count);
                wants |= l.wants_prefetch;
            }
            if (ready != v->peers) continue;
            int n = 0;
            for (u32 i = 0; i < v->peers; ++i) {
                const auto* list = v->messages + size_t(base + i) * v->width;
                for (u32 j = 0; j < v->lanes[base + i].reads; ++j, ++n) {
                    v->merged_rows[n] = list[j].row;
                    v->merged_slots[n] = list[j].slot;
                }
            }
            batch[0] = group; batch[1] = n; batch[2] = count; batch[3] = wants;
            return 0;
        }
        if (int rc = wait_word(&v->h->posted, seq, nullptr)) return v->fail(rc);
    }
}
static void sd_complete(View* v, const int* batch) {
    for (int i = 0; i < batch[1]; ++i)
        if (u32(v->merged_slots[i]) < v->regular) store(&v->meta[v->merged_slots[i]].ready, 1);
    for (u32 i = 0; i < v->peers; ++i) {
        Lane& lane = v->lanes[batch[0] * v->peers + i];
        lane.count = batch[2];
        lane.wants_prefetch = batch[3];
        store(&lane.state, kDone);
    }
    signal(&v->h->completed);
}

extern "C" void sd_serve(View* v, void* engine, uint8_t* codes, uint8_t* scales,
                         int64_t capacity, char* detail) {
    int batch[4]{};
    ssdf_error error{};
    while (sd_next(v, batch) == 0) {
        const int layer = batch[0] % kLayers, n = batch[1];
        if (n && ssdf_fill_layer(engine, layer, v->merged_rows.data(), v->merged_slots.data(),
                                 n, codes, scales, capacity, nullptr, &error)) {
            std::memcpy(detail, error.detail, sizeof(error.detail));
            v->fail(EIO);  // Never expose a partially filled window to any publisher.
            return;
        }
        __atomic_add_fetch(&v->counts[layer][0], 1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&v->counts[layer][1], n, __ATOMIC_RELAXED);
        sd_complete(v, batch);
    }
}

extern "C" void sd_reader_counts(View* v, u64* out) {
    for (int layer = 0; layer < kLayers; ++layer)
        for (int i = 0; i < 2; ++i)
            *out++ = __atomic_load_n(&v->counts[layer][i], __ATOMIC_RELAXED);
}
