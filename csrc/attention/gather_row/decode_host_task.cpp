// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
//
// Decode CPU gather: in-graph HostTask during ACL graph capture and a direct
// synchronous path outside capture.
//
// One HOST task is recorded on the decode copy stream per `_swap_rows` call
// during ACL graph capture (FULL or PIECEWISE). Outside capture, RunImpl copies
// the plan into the per-arena pinned mirror on the caller's stream, then runs
// the same CPU pack synchronously. On every replay the callback:
//   1. reads the step's compact plan (counts/source/destination) from the
//      pinned per-arena mirror filled before the HOST task;
//   2. walks the plan with gather_row_decode_work.h (counts clamp, invalid skip,
//      source >= host_rows clears, stable sort by slot, HMA address-contiguous
//      segments) and packs each segment into a 256 KiB pinned staging slot;
//   3. H2D-copies each segment to hot_base + SlotBytesAt(slot_begin) with
//      span = slots * row_bytes (never across a padded block gap) and signals a
//      captured device value-wait handshake (or, as a fallback, synchronizes the
//      DMA stream with a timeout), so the copy stream's _layer_ready_event
//      orders the attention consumer after the writes without the callback
//      blocking on the DMA stream.
//
// Design constraints enforced here:
//   * per-stream arenas: up to GATHER_ROW_DEDICATED_ARENAS (default 24; an A2
//     dense 78-layer decode has ~21 copy streams) get their own DMA stream,
//     pinned staging and pairs so their callbacks do not serialize their H2D;
//     extra streams share one overflow arena. A callback that switches the
//     overflow arena to a different copy stream synchronizes the shared DMA
//     stream before refilling staging (cross-stream staging reuse);
//   * fail-fast watchdog: each handshake payload carries a captured
//     RECORD_EXTERNAL marker after its value wait. The callback arms a timestamp
//     in host memory; a background watchdog queries the marker and aborts the
//     process (stderr FATAL + _Exit(1)) if a wait stays unrecorded for the
//     configured timeout (default 5000 ms) instead of hanging the graph forever;
//   * the target device is the caller's `device_id`; enqueue/run verify the
//     current ACL device matches the prepared target and otherwise return
//     DEVICE_MISMATCH;
//   * capture-time enqueue does no ACL resource allocation; prepare allocates
//     everything before capture, and the callback never allocates;
//   * plan pointers are the actual slice data_ptr() captured at enqueue time
//     (slice offset > 0 included); the plan is re-read on every replay, with no
//     _version/_PlanState cache;
//   * graph destroy callbacks only retire payloads; arenas and payloads are
//     freed by release_all after every graph is gone and no callback is in
//     flight (callers synchronize the device before destroy/release);
//   * replay errors have no return channel: the callback writes a fatal line to
//     stderr with write(2) and terminates the process with _Exit(1), never
//     leaving the attention consumer to read a stale/partially written cache.
//
// The library links only libascendcl / libpthread / libstdc++; it does not
// include torch or Python headers.

#include "decode_host_task.h"

#include "gather_row_decode_work.h"

#include <acl/acl.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace vllm_ascend {
namespace gather_row {
namespace hosttask {
namespace {

using decode::BuildCompactPairs;
using decode::DecodeSegment;
using decode::ForEachSegment;
using decode::PackSegmentPairsCoalesced;
using decode::PrefetchHostRows;
using decode::SortPairsByDstStable;

// A2 dense full (78-layer) decode has ~21 index groups -> ~21 copy streams.
// Each gets a dedicated arena (DMA stream + staging + pairs); compile with
// -DGATHER_ROW_DEDICATED_ARENAS=N to trade pinned host memory for concurrency.
#ifndef GATHER_ROW_DEDICATED_ARENAS
#define GATHER_ROW_DEDICATED_ARENAS 24
#endif
constexpr int kDedicatedArenas = GATHER_ROW_DEDICATED_ARENAS;
constexpr int kArenaCount = kDedicatedArenas + 1;
// Watchdog poll period; the per-context timeout (default 5000 ms) bounds how
// long a captured value wait may stay unrecorded before the process is aborted.
constexpr int32_t kWatchdogPeriodMs = 50;
// Maximum bytes of one segment piece (a segment is split at max_piece_slots =
// kStagingBytesPerSlot / row_bytes so one segment always fits in one piece).
constexpr int64_t kStagingBytesPerSlot = 256 * 1024;
// One pinned staging buffer per arena; segments are packed into it and moved by
// one aclrtMemcpyAsync H2D per segment. H2D completion is signalled from the
// callback to the copy stream with a captured device value-wait handshake
// (`aclrtValueWait` captured on the copy stream, `aclrtValueWrite` on the DMA
// stream after the H2D): the HOST task no longer blocks on the DMA stream, so a
// callback can overlap the previous callback's H2D while the copy stream's
// consumer (upstream `_layer_ready_event` + attention) still runs after the
// H2D writes. On A2/CANN 9.3 a captured external event wait (WAIT_EXTERNAL)
// only pairs with a captured RECORD_EXTERNAL node and cannot observe a callback
// record on the out-of-capture DMA stream; a captured value write+wait pair
// does order the out-of-capture DMA stream (verified with cleared buffers,
// per-replay distinct source data, 4-8 MB / 16 segments over 100+ replays; see
// README probes). If the runtime rejects the captured value tasks, the payload
// falls back to the old callback-side
// `aclrtSynchronizeStreamWithTimeout` (handshake=false). The staging buffer is
// chunked only when it fills (that mid-walk sync is kept).
constexpr int64_t kStagingBufferBytes = 1024 * 1024;
// Staging batch H2D: descriptors are collected while packing and submitted with
// aclrtMemcpyBatchAsync in chunks of at most kMaxBatchDescriptors. On A2/CANN
// 9.3 a batch copy is ordered before a following aclrtValueWrite on the same
// DMA stream (verified with cleared buffers, per-replay distinct data and 8
// replays), which is what the per-payload handshake signal relies on. Batch is
// used only when the handshake is active; if the runtime rejects a batch call
// (rc != 0) the pending descriptors are retried one-by-one with
// aclrtMemcpyAsync and this context stays on the per-segment path afterwards.
constexpr size_t kMaxBatchDescriptors = 1024;
// Per-device pre-allocated plan queues: each payload owns one pinned mirror for
// its D2H plan (filled by pre-recorded graph MEMCPY tasks) and one done event
// (waited on by the copy stream after the HOST task). Never reused while a
// graph is alive, so slots are bounded; exhaustion rejects the payload.
// W2-08: 512 slots cover a dense 78-layer model with three FULL capture
// graphs (all-layer: 78 * 3 = 234; hybrid followers: 57 * 3 = 171) with
// headroom for MTP layers / extra capture sizes; any further staged
// payload is rejected with budget_rejected. Pinned plan mirrors
// cost ~65.6 KiB/slot (~33.6 MiB at 512; 8.4 MiB at 128). Handshake/WD
// builds also keep one device flag (8 B) and one marker event per slot
// (~4 KiB flags + 512 events, not counted in pinned_bytes).
constexpr int kPayloadSlots = 512;
constexpr int32_t kDefaultTimeoutMs = 5000;
constexpr int64_t kMaxPairCapacity = 1LL << 18;
constexpr int64_t kPinnedAlign = 64;
constexpr int kHistBuckets = 32;
constexpr int kHistKinds = 6;
constexpr int kTaskTypeCount = 32;

enum HistKind {
    kHistTotal = 0,
    kHistD2h = 1,
    kHistPack = 2,
    kHistSubmit = 3,
    kHistSync = 4,
    kHistSegments = 5,
};

struct GlobalStats {
    std::atomic<int64_t> callbacks{0};
    std::atomic<int64_t> empty_callbacks{0};
    std::atomic<int64_t> guard_skips{0};
    std::atomic<int64_t> guard_query_errors{0};
    std::atomic<int64_t> errors{0};
    std::atomic<int64_t> d2h_bytes{0};
    std::atomic<int64_t> h2d_bytes{0};
    std::atomic<int64_t> segments{0};
    std::atomic<int64_t> active_pairs{0};
    std::atomic<int64_t> max_active_pairs{0};
    std::atomic<int64_t> max_segments{0};
    std::atomic<int64_t> enqueue_armed{0};
    std::atomic<int64_t> enqueue_not_capturing{0};
    std::atomic<int64_t> enqueue_geometry_rejected{0};
    std::atomic<int64_t> enqueue_budget_rejected{0};
    std::atomic<int64_t> enqueue_register_failed{0};
    std::atomic<int64_t> enqueue_launch_failed{0};
    std::atomic<int64_t> enqueue_capture_failed{0};
    std::atomic<int64_t> graphs_destroyed{0};
    std::atomic<int64_t> in_flight{0};
    std::atomic<int64_t> total_sum_ns{0};
    std::atomic<int64_t> total_max_ns{0};
    std::atomic<int64_t> d2h_sum_ns{0};
    std::atomic<int64_t> d2h_max_ns{0};
    std::atomic<int64_t> pack_sum_ns{0};
    std::atomic<int64_t> pack_max_ns{0};
    std::atomic<int64_t> submit_sum_ns{0};
    std::atomic<int64_t> submit_max_ns{0};
    std::atomic<int64_t> sync_sum_ns{0};
    std::atomic<int64_t> sync_max_ns{0};
    std::atomic<int64_t> handshake_signals{0};
    std::atomic<int64_t> enqueue_handshake{0};
    std::atomic<int64_t> enqueue_device_mismatch{0};
    std::atomic<int64_t> batch_h2d{0};
    std::atomic<int64_t> batch_fallbacks{0};
    std::atomic<uint64_t> hist[kHistKinds][kHistBuckets]{};
    std::atomic<int> debug_fail_stage{0};
};

struct HostTaskContext;
struct StreamArena;
struct HostTaskPayload;

struct HostTaskPayload {
    HostTaskContext *ctx = nullptr;
    StreamArena *arena = nullptr;
    const uint8_t *host_base = nullptr;
    uint8_t *hot_base = nullptr;
    // Device plan pointers captured at enqueue time (diagnostics/identity only;
    // the callback reads the pinned mirrors below).
    const int32_t *source = nullptr;
    const int32_t *destination = nullptr;
    const int32_t *counts = nullptr;
    // Pinned per-payload mirrors filled by pre-recorded D2H MEMCPY tasks on the
    // copy stream before the HOST task on every replay.
    const int32_t *mirror_counts = nullptr;
    const int32_t *mirror_source = nullptr;
    const int32_t *mirror_destination = nullptr;
    int64_t d2h_bytes = 0;
    int64_t rows = 0;
    int64_t top_k = 0;
    int64_t host_rows = 0;
    int64_t hot_rows = 0;
    int64_t row_bytes = 0;
    int64_t hot_block = 0;
    int64_t hot_stride_bytes = 0;
    int64_t hot_bytes = 0;
    aclrtStream capture_stream = nullptr;
    int32_t acl_device_id = -1;
    // Device uint64_t flag for the value-wait handshake. `handshake` is set only
    // when the capture stream accepted the wait before this payload's HOST task;
    // the callback then signals on every non-Fatal exit path instead of
    // synchronizing the DMA stream.
    uint64_t *signal_flag = nullptr;
    bool handshake = false;
    // Watchdog: set by the callback when it starts, cleared by the watchdog once
    // the captured RECORD_EXTERNAL marker event (recorded after the value wait)
    // reports COMPLETE. If the marker stays NOT_READY for ctx->timeout_ms the
    // watchdog aborts the process (stderr FATAL + _Exit(1)).
    aclrtEvent marker_event = nullptr;
    std::atomic<uint64_t> watchdog_armed_ns{0};
    // The replay-period capture guard is queried once per payload: if a platform
    // executed a callback during capture it would be the first execution.
    std::atomic<bool> guard_checked{false};
};

struct GraphEntry {
    HostTaskContext *ctx = nullptr;
    aclmdlRI model_ri = nullptr;
    std::vector<std::unique_ptr<HostTaskPayload>> payloads;
    GraphEntry *retired_next = nullptr;
};

struct PlanMirror {
    int32_t *counts = nullptr;
    int32_t *source = nullptr;
    int32_t *destination = nullptr;
    // Device uint64_t handshake flag for this payload slot (per-payload scope;
    // never shared between payloads/streams/graphs). 0 = idle, 1 = H2D done.
    uint64_t *signal_flag = nullptr;
    // Per-payload watchdog marker event (captured RECORD_EXTERNAL after the wait).
    aclrtEvent marker_event = nullptr;
    bool used = false;
};

struct StreamArena {
    int32_t acl_device_id = -1;
    aclrtStream dma_stream = nullptr;
    aclrtStream bound_stream = nullptr;
    std::mutex mutex;
    std::atomic<int64_t> in_flight{0};
    uint8_t *pinned_block = nullptr;
    int64_t pinned_bytes = 0;
    uint8_t *staging = nullptr;
    int64_t staging_capacity = 0;
    // Pinned plan mirror for the direct/eager run() path; guarded by `mutex`
    // like the staging buffer.
    uint8_t *direct_mirror_block = nullptr;
    int64_t direct_mirror_bytes = 0;
    int32_t *direct_counts = nullptr;
    int32_t *direct_source = nullptr;
    int32_t *direct_destination = nullptr;
    int64_t *pairs = nullptr;
    int64_t *sort_scratch = nullptr;
    int64_t pair_capacity = 0;
    // Batch H2D descriptor scratch, sized pair_capacity and allocated in
    // AllocateArena so the callback never allocates.
    void **batch_dsts = nullptr;
    void **batch_srcs = nullptr;
    size_t *batch_sizes = nullptr;
    size_t *batch_maxs = nullptr;
    int64_t max_rows = 0;
    int64_t max_topk = 0;
    // Copy stream of the last non-empty handshake callback that used `staging`
    // (guarded by `mutex`). Used only when this arena is shared by several copy
    // streams (overflow) to synchronize the shared DMA stream before refilling
    // staging after a cross-stream switch.
    aclrtStream last_stream = nullptr;
};

struct HostTaskContext {
    int32_t device_id = -1;
    int32_t acl_device_id = -1;
    int64_t max_rows = 0;
    int64_t max_topk = 0;
    int64_t pair_capacity = 0;
    int32_t timeout_ms = kDefaultTimeoutMs;
    int64_t pinned_bytes = 0;
    std::vector<std::unique_ptr<StreamArena>> arenas;
    std::unordered_map<aclrtStream, StreamArena *> stream_arena;
    std::unordered_map<aclmdlRI, std::unique_ptr<GraphEntry>> graphs;
    GraphEntry *retired_head = nullptr;
    int64_t retired_payloads = 0;
    PlanMirror mirrors[kPayloadSlots];
    uint8_t *mirror_block = nullptr;
    int64_t mirror_bytes = 0;
    // One uint64_t device flag per payload slot (8 * kPayloadSlots bytes).
    uint64_t *signal_block = nullptr;
    int64_t signal_bytes = 0;
    // Sticky per-context batch fallback: set when aclrtMemcpyBatchAsync fails
    // (rc != 0); later callbacks submit the packed segments one by one.
    std::atomic<bool> batch_disabled{false};
};

// Function-local heap state never destroyed by static destructors: ACL callback
// threads may still run while the process tears down modules, and this mirrors
// the existing sparse-offload graph registry pattern.
std::mutex &GlobalMutex()
{
    static auto *mutex = new std::mutex();
    return *mutex;
}

std::unordered_map<int32_t, std::unique_ptr<HostTaskContext>> &Contexts()
{
    static auto *contexts = new std::unordered_map<int32_t, std::unique_ptr<HostTaskContext>>();
    return *contexts;
}

GlobalStats &Stats()
{
    static auto *stats = new GlobalStats();
    return *stats;
}

inline void WriteStderr(const char *buf, int len) noexcept
{
    int offset = 0;
    while (offset < len) {
        const ssize_t written = ::write(2, buf + offset, static_cast<size_t>(len - offset));
        if (written <= 0) {
            break;
        }
        offset += static_cast<int>(written);
    }
}

inline void LogLine(const char *fmt, ...) noexcept
{
    char buf[384];
    va_list args;
    va_start(args, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n > 0) {
        WriteStderr(buf, n < static_cast<int>(sizeof(buf)) ? n : static_cast<int>(sizeof(buf)) - 1);
    }
}

inline int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

inline uint64_t NowNs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline void AddCounter(std::atomic<int64_t> &counter, int64_t delta) noexcept
{
    counter.fetch_add(delta, std::memory_order_relaxed);
}

inline void UpdateMax(std::atomic<int64_t> &target, int64_t value) noexcept
{
    int64_t current = target.load(std::memory_order_relaxed);
    while (value > current &&
           !target.compare_exchange_weak(current, value, std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
    }
}

inline void AddSumMax(std::atomic<int64_t> &sum, std::atomic<int64_t> &maximum, int64_t value) noexcept
{
    sum.fetch_add(value, std::memory_order_relaxed);
    UpdateMax(maximum, value);
}

inline int HistBucket(uint64_t value) noexcept
{
    const uint64_t clamped = value == 0 ? 1 : value;
    int bucket = 0;
    while (bucket < kHistBuckets - 1 && clamped > (uint64_t{1} << bucket)) {
        ++bucket;
    }
    return bucket;
}

inline void RecordHist(HistKind kind, uint64_t value) noexcept
{
    Stats().hist[kind][HistBucket(value)].fetch_add(1, std::memory_order_relaxed);
}

[[noreturn]] void Fatal(const HostTaskPayload *p, const char *stage, int64_t code) noexcept
{
    AddCounter(Stats().errors, 1);
    char buf[512];
    int n = 0;
    if (p != nullptr) {
        n = std::snprintf(buf, sizeof(buf),
                          "[hisparse][hosttask] FATAL stage=%s code=%lld rows=%lld topk=%lld row_bytes=%lld "
                          "hot_block=%lld hot_stride=%lld hot_rows=%lld host_rows=%lld device=%d\n",
                          stage, static_cast<long long>(code), static_cast<long long>(p->rows),
                          static_cast<long long>(p->top_k), static_cast<long long>(p->row_bytes),
                          static_cast<long long>(p->hot_block), static_cast<long long>(p->hot_stride_bytes),
                          static_cast<long long>(p->hot_rows), static_cast<long long>(p->host_rows),
                          static_cast<int>(p->acl_device_id));
    } else {
        n = std::snprintf(buf, sizeof(buf), "[hisparse][hosttask] FATAL stage=%s code=%lld\n", stage,
                          static_cast<long long>(code));
    }
    if (n > 0) {
        WriteStderr(buf, n < static_cast<int>(sizeof(buf)) ? n : static_cast<int>(sizeof(buf)) - 1);
    }
    std::_Exit(1);
}

inline void CheckAcl(const HostTaskPayload *p, aclError rc, const char *stage) noexcept
{
    if (rc != ACL_SUCCESS) {
        Fatal(p, stage, static_cast<int64_t>(rc));
    }
}

inline void CheckInjected(const HostTaskPayload *p, int stage, const char *name) noexcept
{
    if (Stats().debug_fail_stage.load(std::memory_order_relaxed) == stage) {
        Fatal(p, name, static_cast<int64_t>(stage));
    }
}

struct DeviceScope {
    int32_t previous = -1;
    bool restore = false;
    bool ok = true;

    explicit DeviceScope(int32_t device_id) noexcept
    {
        if (device_id < 0) {
            ok = false;
            return;
        }
        int32_t current = -1;
        const aclError get_rc = aclrtGetDevice(&current);
        if (get_rc == ACL_SUCCESS && current == device_id) {
            return;
        }
        const aclError set_rc = aclrtSetDevice(device_id);
        if (set_rc != ACL_SUCCESS) {
            ok = false;
            return;
        }
        if (get_rc == ACL_SUCCESS) {
            previous = current;
            restore = true;
        }
    }

    ~DeviceScope()
    {
        if (restore && previous >= 0) {
            const aclError ignored = aclrtSetDevice(previous);
            (void)ignored;
        }
    }
};

void FreeArenaStorage(StreamArena *arena) noexcept
{
    if (arena == nullptr) {
        return;
    }
    if (arena->dma_stream != nullptr) {
        const aclError ignored = aclrtDestroyStream(arena->dma_stream);
        (void)ignored;
        arena->dma_stream = nullptr;
    }
    delete[] arena->pairs;
    arena->pairs = nullptr;
    delete[] arena->sort_scratch;
    arena->sort_scratch = nullptr;
    delete[] arena->batch_dsts;
    arena->batch_dsts = nullptr;
    delete[] arena->batch_srcs;
    arena->batch_srcs = nullptr;
    delete[] arena->batch_sizes;
    arena->batch_sizes = nullptr;
    delete[] arena->batch_maxs;
    arena->batch_maxs = nullptr;
    if (arena->pinned_block != nullptr) {
        const aclError ignored = aclrtFreeHost(arena->pinned_block);
        (void)ignored;
        arena->pinned_block = nullptr;
    }
    if (arena->direct_mirror_block != nullptr) {
        const aclError ignored = aclrtFreeHost(arena->direct_mirror_block);
        (void)ignored;
        arena->direct_mirror_block = nullptr;
    }
    arena->staging = nullptr;
    arena->staging_capacity = 0;
    arena->direct_counts = nullptr;
    arena->direct_source = nullptr;
    arena->direct_destination = nullptr;
    arena->direct_mirror_bytes = 0;
    arena->pinned_bytes = 0;
    arena->bound_stream = nullptr;
}

void FreeMirrorStorage(HostTaskContext *ctx) noexcept
{
    if (ctx == nullptr) {
        return;
    }
    for (int i = 0; i < kPayloadSlots; ++i) {
        PlanMirror &mirror = ctx->mirrors[i];
        mirror.counts = nullptr;
        mirror.source = nullptr;
        mirror.destination = nullptr;
        mirror.signal_flag = nullptr;
        if (mirror.marker_event != nullptr) {
            // Marker events are released only with the context: no graph is live
            // and the caller synchronized before DestroyContextResources.
            const aclError ignored = aclrtDestroyEvent(mirror.marker_event);
            (void)ignored;
            mirror.marker_event = nullptr;
        }
        mirror.used = false;
    }
    if (ctx->mirror_block != nullptr) {
        const aclError ignored = aclrtFreeHost(ctx->mirror_block);
        (void)ignored;
        ctx->mirror_block = nullptr;
    }
    ctx->mirror_bytes = 0;
    if (ctx->signal_block != nullptr) {
        // Device flags are released only after the caller synchronized every DMA
        // stream and no graph is live (DestroyContextResources does both).
        const aclError ignored = aclrtFree(ctx->signal_block);
        (void)ignored;
        ctx->signal_block = nullptr;
    }
    ctx->signal_bytes = 0;
}

bool SyncArena(StreamArena *arena, int32_t timeout_ms) noexcept
{
    if (arena == nullptr || arena->dma_stream == nullptr) {
        return true;
    }
    return aclrtSynchronizeStreamWithTimeout(arena->dma_stream, timeout_ms) == ACL_SUCCESS;
}

bool SyncAllArenas(HostTaskContext *ctx) noexcept
{
    if (ctx == nullptr) {
        return true;
    }
    for (auto &arena : ctx->arenas) {
        if (!SyncArena(arena.get(), ctx->timeout_ms)) {
            return false;
        }
    }
    return true;
}

void DestroyContextResources(HostTaskContext *ctx)
{
    if (ctx == nullptr) {
        return;
    }
    DeviceScope scope(ctx->acl_device_id);
    // Async H2D: the callback no longer synchronizes; drain every DMA stream
    // before freeing staging/payload mirrors/events. Callers synchronize first;
    // this is the last safety net for a pending DMA.
    if (!SyncAllArenas(ctx)) {
        LogLine("[hisparse][hosttask] destroy: dma stream sync failed before release\n");
    }
    FreeMirrorStorage(ctx);
    GraphEntry *entry = ctx->retired_head;
    ctx->retired_head = nullptr;
    while (entry != nullptr) {
        GraphEntry *next = entry->retired_next;
        delete entry;
        entry = next;
    }
    ctx->retired_payloads = 0;
    for (auto &arena : ctx->arenas) {
        FreeArenaStorage(arena.get());
    }
    ctx->arenas.clear();
    ctx->stream_arena.clear();
    ctx->pinned_bytes = 0;
}

bool AllocateArena(StreamArena *arena, int64_t max_rows, int64_t max_topk, int64_t pair_capacity,
                   int32_t acl_device_id)
{
    arena->acl_device_id = acl_device_id;
    arena->max_rows = max_rows;
    arena->max_topk = max_topk;
    arena->pair_capacity = pair_capacity;
    arena->staging_capacity = kStagingBufferBytes;
    void *raw = nullptr;
    if (aclrtMallocHost(&raw, static_cast<size_t>(arena->staging_capacity)) != ACL_SUCCESS || raw == nullptr) {
        return false;
    }
    arena->pinned_block = static_cast<uint8_t *>(raw);
    arena->staging = arena->pinned_block;
    arena->pinned_bytes = arena->staging_capacity;
    const int64_t counts_slot = AlignUp(max_rows * static_cast<int64_t>(sizeof(int32_t)), kPinnedAlign);
    const int64_t plan_slot = AlignUp(pair_capacity * static_cast<int64_t>(sizeof(int32_t)), kPinnedAlign);
    const int64_t direct_mirror_bytes = counts_slot + 2 * plan_slot;
    void *direct_raw = nullptr;
    if (aclrtMallocHost(&direct_raw, static_cast<size_t>(direct_mirror_bytes)) != ACL_SUCCESS ||
        direct_raw == nullptr) {
        FreeArenaStorage(arena);
        return false;
    }
    arena->direct_mirror_block = static_cast<uint8_t *>(direct_raw);
    arena->direct_mirror_bytes = direct_mirror_bytes;
    arena->direct_counts = reinterpret_cast<int32_t *>(arena->direct_mirror_block);
    arena->direct_source = reinterpret_cast<int32_t *>(arena->direct_mirror_block + counts_slot);
    arena->direct_destination = reinterpret_cast<int32_t *>(arena->direct_mirror_block + counts_slot + plan_slot);
    arena->pinned_bytes += direct_mirror_bytes;
    arena->pairs = new (std::nothrow) int64_t[static_cast<size_t>(pair_capacity)];
    arena->sort_scratch = new (std::nothrow) int64_t[static_cast<size_t>(pair_capacity)];
    arena->batch_dsts = new (std::nothrow) void *[static_cast<size_t>(pair_capacity)];
    arena->batch_srcs = new (std::nothrow) void *[static_cast<size_t>(pair_capacity)];
    arena->batch_sizes = new (std::nothrow) size_t[static_cast<size_t>(pair_capacity)];
    arena->batch_maxs = new (std::nothrow) size_t[static_cast<size_t>(pair_capacity)];
    if (arena->pairs == nullptr || arena->sort_scratch == nullptr || arena->batch_dsts == nullptr ||
        arena->batch_srcs == nullptr || arena->batch_sizes == nullptr || arena->batch_maxs == nullptr) {
        FreeArenaStorage(arena);
        return false;
    }
    if (aclrtCreateStream(&arena->dma_stream) != ACL_SUCCESS || arena->dma_stream == nullptr) {
        FreeArenaStorage(arena);
        return false;
    }
    return true;
}

bool CreateContextResources(HostTaskContext *ctx)
{
    DeviceScope scope(ctx->acl_device_id);
    if (!scope.ok) {
        return false;
    }
    for (int i = 0; i < kArenaCount; ++i) {
        auto arena = std::make_unique<StreamArena>();
        if (!AllocateArena(arena.get(), ctx->max_rows, ctx->max_topk, ctx->pair_capacity, ctx->acl_device_id)) {
            FreeArenaStorage(arena.get());
            for (auto &created : ctx->arenas) {
                FreeArenaStorage(created.get());
            }
            ctx->arenas.clear();
            ctx->stream_arena.clear();
            ctx->pinned_bytes = 0;
            return false;
        }
        ctx->pinned_bytes += arena->pinned_bytes;
        ctx->arenas.push_back(std::move(arena));
    }
    // Per-payload plan queues: pinned mirrors + done events, allocated before
    // capture so enqueue/callback never allocate.
    const int64_t counts_slot = AlignUp(ctx->max_rows * static_cast<int64_t>(sizeof(int32_t)), kPinnedAlign);
    const int64_t plan_slot = AlignUp(ctx->pair_capacity * static_cast<int64_t>(sizeof(int32_t)), kPinnedAlign);
    const int64_t slot_bytes = counts_slot + 2 * plan_slot;
    const int64_t mirror_bytes = slot_bytes * kPayloadSlots;
    void *raw = nullptr;
    if (aclrtMallocHost(&raw, static_cast<size_t>(mirror_bytes)) != ACL_SUCCESS || raw == nullptr) {
        for (auto &created : ctx->arenas) {
            FreeArenaStorage(created.get());
        }
        ctx->arenas.clear();
        ctx->stream_arena.clear();
        ctx->pinned_bytes = 0;
        return false;
    }
    ctx->mirror_block = static_cast<uint8_t *>(raw);
    ctx->mirror_bytes = mirror_bytes;
    ctx->pinned_bytes += mirror_bytes;
    for (int i = 0; i < kPayloadSlots; ++i) {
        uint8_t *base = ctx->mirror_block + static_cast<int64_t>(i) * slot_bytes;
        PlanMirror &mirror = ctx->mirrors[i];
        mirror.counts = reinterpret_cast<int32_t *>(base);
        mirror.source = reinterpret_cast<int32_t *>(base + counts_slot);
        mirror.destination = reinterpret_cast<int32_t *>(base + counts_slot + plan_slot);
        mirror.signal_flag = nullptr;
        mirror.used = false;
    }
    // Per-payload device handshake flags: one uint64_t per slot, zeroed up front
    // (the captured prologue also writes 0 on every replay, so a reused slot can
    // never start with a stale 1).
    const int64_t signal_bytes = static_cast<int64_t>(sizeof(uint64_t)) * kPayloadSlots;
    void *signal_raw = nullptr;
    if (aclrtMalloc(&signal_raw, static_cast<size_t>(signal_bytes), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        signal_raw == nullptr) {
        FreeMirrorStorage(ctx);
        for (auto &created : ctx->arenas) {
            FreeArenaStorage(created.get());
        }
        ctx->arenas.clear();
        ctx->stream_arena.clear();
        ctx->pinned_bytes = 0;
        return false;
    }
    ctx->signal_block = static_cast<uint64_t *>(signal_raw);
    ctx->signal_bytes = signal_bytes;
    if (aclrtMemset(ctx->signal_block, static_cast<size_t>(signal_bytes), 0,
                    static_cast<size_t>(signal_bytes)) != ACL_SUCCESS) {
        FreeMirrorStorage(ctx);
        for (auto &created : ctx->arenas) {
            FreeArenaStorage(created.get());
        }
        ctx->arenas.clear();
        ctx->stream_arena.clear();
        ctx->pinned_bytes = 0;
        return false;
    }
    for (int i = 0; i < kPayloadSlots; ++i) {
        ctx->mirrors[i].signal_flag = ctx->signal_block + i;
        ctx->mirrors[i].marker_event = nullptr;
    }
    // Per-payload watchdog marker events: created with ACL_EVENT_SYNC (0x1) and
    // recorded inside the graph with ACL_EVENT_RECORD_EXTERNAL (0x1); the host
    // can then query the real record status (NOT_READY while a replay is stuck).
    for (int i = 0; i < kPayloadSlots; ++i) {
        aclrtEvent marker = nullptr;
        if (aclrtCreateEventExWithFlag(&marker, ACL_EVENT_SYNC) != ACL_SUCCESS || marker == nullptr) {
            FreeMirrorStorage(ctx);
            for (auto &created : ctx->arenas) {
                FreeArenaStorage(created.get());
            }
            ctx->arenas.clear();
            ctx->stream_arena.clear();
            ctx->pinned_bytes = 0;
            return false;
        }
        ctx->mirrors[i].marker_event = marker;
    }
    return true;
}

StreamArena *AssignArenaLocked(HostTaskContext *ctx, aclrtStream stream)
{
    auto found = ctx->stream_arena.find(stream);
    if (found != ctx->stream_arena.end()) {
        return found->second;
    }
    for (int i = 0; i < kDedicatedArenas; ++i) {
        StreamArena *arena = ctx->arenas[static_cast<size_t>(i)].get();
        if (arena->bound_stream == nullptr) {
            arena->bound_stream = stream;
            ctx->stream_arena.emplace(stream, arena);
            return arena;
        }
    }
    StreamArena *overflow = ctx->arenas[static_cast<size_t>(kArenaCount - 1)].get();
    ctx->stream_arena.emplace(stream, overflow);
    return overflow;
}

void GraphDestroyed(void *args) noexcept
{
    auto *entry = static_cast<GraphEntry *>(args);
    if (entry == nullptr || entry->ctx == nullptr) {
        return;
    }
    HostTaskContext *ctx = entry->ctx;
    int64_t payloads = 0;
    {
        std::lock_guard<std::mutex> lock(GlobalMutex());
        auto &graphs = ctx->graphs;
        auto it = graphs.find(entry->model_ri);
        if (it == graphs.end() || it->second.get() != entry) {
            return;
        }
        payloads = static_cast<int64_t>(entry->payloads.size());
        // Move ownership to the retired list before erasing the map entry: the
        // payloads must stay alive for any callback that is still in flight (the
        // caller is required to synchronize before destroying a graph, but a
        // payload must never be freed under a running callback).
        it->second.release();
        graphs.erase(it);
        entry->retired_next = ctx->retired_head;
        ctx->retired_head = entry;
        ctx->retired_payloads += payloads;
        AddCounter(Stats().graphs_destroyed, 1);
    }
    LogLine("[hisparse][hosttask] graph destroyed model_ri=%llu payloads=%lld\n",
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(entry->model_ri)),
            static_cast<long long>(payloads));
}

void RecordEmptyCallback(uint64_t total_ns, uint64_t d2h_ns, int64_t d2h_bytes) noexcept
{
    GlobalStats &s = Stats();
    AddCounter(s.callbacks, 1);
    AddCounter(s.empty_callbacks, 1);
    AddCounter(s.d2h_bytes, d2h_bytes);
    AddSumMax(s.total_sum_ns, s.total_max_ns, static_cast<int64_t>(total_ns));
    AddSumMax(s.d2h_sum_ns, s.d2h_max_ns, static_cast<int64_t>(d2h_ns));
    RecordHist(kHistTotal, total_ns);
    RecordHist(kHistD2h, d2h_ns);
    RecordHist(kHistSegments, 1);
}

void RecordCallback(uint64_t total_ns, uint64_t d2h_ns, uint64_t pack_ns, uint64_t submit_ns, uint64_t sync_ns,
                    int64_t segment_count, int64_t pair_count, int64_t d2h_bytes, int64_t h2d_bytes) noexcept
{
    GlobalStats &s = Stats();
    AddCounter(s.callbacks, 1);
    AddCounter(s.segments, segment_count);
    AddCounter(s.active_pairs, pair_count);
    AddCounter(s.d2h_bytes, d2h_bytes);
    AddCounter(s.h2d_bytes, h2d_bytes);
    UpdateMax(s.max_segments, segment_count);
    UpdateMax(s.max_active_pairs, pair_count);
    AddSumMax(s.total_sum_ns, s.total_max_ns, static_cast<int64_t>(total_ns));
    AddSumMax(s.d2h_sum_ns, s.d2h_max_ns, static_cast<int64_t>(d2h_ns));
    AddSumMax(s.pack_sum_ns, s.pack_max_ns, static_cast<int64_t>(pack_ns));
    AddSumMax(s.submit_sum_ns, s.submit_max_ns, static_cast<int64_t>(submit_ns));
    AddSumMax(s.sync_sum_ns, s.sync_max_ns, static_cast<int64_t>(sync_ns));
    RecordHist(kHistTotal, total_ns);
    RecordHist(kHistD2h, d2h_ns);
    RecordHist(kHistPack, pack_ns);
    RecordHist(kHistSubmit, submit_ns);
    RecordHist(kHistSync, sync_ns);
    RecordHist(kHistSegments, 1 + static_cast<uint64_t>(segment_count));
}

struct InFlightGuard {
    HostTaskPayload *payload;
    explicit InFlightGuard(HostTaskPayload *p) noexcept : payload(p)
    {
        payload->arena->in_flight.fetch_add(1, std::memory_order_relaxed);
        Stats().in_flight.fetch_add(1, std::memory_order_relaxed);
    }
    ~InFlightGuard()
    {
        payload->arena->in_flight.fetch_sub(1, std::memory_order_relaxed);
        Stats().in_flight.fetch_sub(1, std::memory_order_relaxed);
    }
};

struct DeviceRestore {
    int32_t previous = -1;
    bool restore = false;
    ~DeviceRestore()
    {
        if (restore && previous >= 0) {
            const aclError ignored = aclrtSetDevice(previous);
            (void)ignored;
        }
    }
};

// Fail-fast watchdog for the captured value-wait handshake. A lost signal (or a
// stuck H2D / aborted wait) would otherwise block the graph forever. Each
// handshake payload has a captured RECORD_EXTERNAL marker right after its value
// wait; the callback arms a host timestamp on entry. The watchdog polls the
// marker: COMPLETE disarms; NOT_READY for longer than ctx->timeout_ms aborts the
// process with a FATAL stderr line. Normal replays clear the marker within
// microseconds of the callback, and an idle engine (no armed payload) performs
// no ACL calls and no per-callback synchronization.
void WatchdogLoop() noexcept
{
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kWatchdogPeriodMs));
        std::lock_guard<std::mutex> lock(GlobalMutex());
        for (const auto &entry : Contexts()) {
            HostTaskContext *ctx = entry.second.get();
            if (ctx == nullptr || ctx->acl_device_id < 0) {
                continue;
            }
            const int32_t timeout_ms = ctx->timeout_ms > 0 ? ctx->timeout_ms : kDefaultTimeoutMs;
            const uint64_t limit_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;
            bool has_armed = false;
            for (const auto &graph : ctx->graphs) {
                for (const auto &owned : graph.second->payloads) {
                    HostTaskPayload *p = owned.get();
                    if (p != nullptr && p->handshake && p->marker_event != nullptr &&
                        p->watchdog_armed_ns.load(std::memory_order_relaxed) != 0) {
                        has_armed = true;
                        break;
                    }
                }
                if (has_armed) {
                    break;
                }
            }
            if (!has_armed) {
                continue;
            }
            DeviceScope scope(ctx->acl_device_id);
            if (!scope.ok) {
                continue;
            }
            for (const auto &graph : ctx->graphs) {
                for (const auto &owned : graph.second->payloads) {
                    HostTaskPayload *p = owned.get();
                    if (p == nullptr || !p->handshake || p->marker_event == nullptr) {
                        continue;
                    }
                    const uint64_t armed = p->watchdog_armed_ns.load(std::memory_order_relaxed);
                    if (armed == 0) {
                        continue;
                    }
                    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
                    if (aclrtQueryEventStatus(p->marker_event, &status) != ACL_SUCCESS) {
                        continue;  // transient query failure: retry next tick
                    }
                    if (status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                        p->watchdog_armed_ns.store(0, std::memory_order_relaxed);
                        continue;
                    }
                    const uint64_t now = NowNs();
                    if (now > armed && now - armed >= limit_ns) {
                        char buf[384];
                        const int n = std::snprintf(
                            buf, sizeof(buf),
                            "[hisparse][hosttask] FATAL stage=watchdog_wait_stuck code=%lld waited_ms=%lld "
                            "timeout_ms=%d device=%d rows=%lld topk=%lld\n",
                            static_cast<long long>(-107019), static_cast<long long>((now - armed) / 1000000ULL),
                            static_cast<int>(timeout_ms), static_cast<int>(ctx->acl_device_id),
                            static_cast<long long>(p->rows), static_cast<long long>(p->top_k));
                        if (n > 0) {
                            WriteStderr(buf, n < static_cast<int>(sizeof(buf)) ? n : static_cast<int>(sizeof(buf)) - 1);
                        }
                        std::_Exit(1);
                    }
                }
            }
        }
    }
}

void EnsureWatchdogStarted() noexcept
{
    static auto *once = new std::once_flag();
    std::call_once(*once, []() {
        try {
            std::thread(WatchdogLoop).detach();
        } catch (...) {
        }
    });
}

// Host->device batch attributes on A2/CANN 9.3: the batch call accepts only
// dstLoc.type == DEVICE with dstLoc.id == the ACL device id of the target
// device, and srcLoc.type == HOST with srcLoc.id == 0 (any other combination
// fails with rc=107000). `acl_device_id` is the payload's prepared target
// device (OH-07: never a current-device query; enqueue already rejected a
// mismatching current device with DEVICE_MISMATCH).
inline void FillBatchAttr(aclrtMemcpyBatchAttr &attr, int32_t acl_device_id) noexcept
{
    std::memset(&attr, 0, sizeof(attr));
    attr.dstLoc.id = static_cast<uint32_t>(acl_device_id);
    attr.dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr.srcLoc.id = 0;
    attr.srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST;
}

// Shared geometry validation for enqueue() (capture) and run() (direct).
// Returns 0 when the layout is usable, otherwise STATUS_GEOMETRY_REJECTED.
int ValidateTaskGeometry(void *stream_ptr, uint64_t host_ptr, uint64_t hot_ptr, uint64_t source_ptr,
                         uint64_t destination_ptr, uint64_t counts_ptr, int64_t rows, int64_t topk,
                         int64_t row_bytes, int64_t hot_block, int64_t hot_stride_bytes, int64_t hot_rows,
                         int64_t host_rows, int64_t hot_bytes, int64_t attention_block_stride, Layout &layout)
{
    if (stream_ptr == nullptr || host_ptr == 0 || hot_ptr == 0 || source_ptr == 0 || destination_ptr == 0 ||
        counts_ptr == 0 || rows <= 0 || topk <= 0 || row_bytes <= 0 || hot_block <= 0 || hot_stride_bytes <= 0 ||
        hot_rows <= 0 || host_rows <= 0 || hot_bytes <= 0) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    if (rows > std::numeric_limits<int64_t>::max() / topk) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    if (row_bytes > kStagingBytesPerSlot || hot_block > std::numeric_limits<int64_t>::max() / row_bytes) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    Layout candidate{};
    candidate.rows = rows;
    candidate.top_k = topk;
    candidate.host_rows = host_rows;
    candidate.hot_rows = hot_rows;
    candidate.row_bytes = row_bytes;
    candidate.hot_block = hot_block;
    candidate.hot_stride_bytes = hot_stride_bytes;
    candidate.hot_bytes = hot_bytes;
    if (hot_stride_bytes % row_bytes != 0) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    const int64_t attention_rows = hot_stride_bytes / row_bytes;
    if (attention_rows % hot_block != 0) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    if (attention_block_stride > 0 && attention_block_stride != attention_rows) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    candidate.attention_block = attention_rows;
    if (ValidateLayout(candidate) != nullptr) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    layout = candidate;
    return 0;
}

void RunHostTaskLocked(HostTaskPayload *p, uint64_t t_start) noexcept
{
    HostTaskContext *ctx = p->ctx;
    StreamArena *arena = p->arena;
    uint64_t pack_ns = 0;
    uint64_t submit_ns = 0;
    uint64_t sync_ns = 0;
    const uint64_t pre_ns = NowNs() - t_start;

    CheckInjected(p, 1, "injected_host_read");

    const int64_t rows = p->rows;
    const int64_t topk = p->top_k;
    // The step's plan was copied into the pinned per-payload mirror by the
    // pre-recorded D2H MEMCPY tasks on the copy stream before this HOST task.
    const int32_t *host_counts = p->mirror_counts;
    const int32_t *host_source = p->mirror_source;
    const int32_t *host_destination = p->mirror_destination;

    int64_t pair_count = 0;
    const int build_rc = BuildCompactPairs(host_source, host_destination, host_counts, rows, topk, p->host_rows,
                                           p->hot_rows, arena->pairs, ctx->pair_capacity, &pair_count);
    if (build_rc != 0) {
        Fatal(p, "build_pairs", build_rc);
    }
    CheckInjected(p, 2, "injected_build");

    if (pair_count == 0) {
        // Empty plan: nothing to copy, but the captured value wait still has to
        // be released on every replay (an empty step must never block the copy
        // stream). This is the only other non-Fatal callback exit besides the
        // normal end of the function.
        if (p->handshake) {
            CheckAcl(p, aclrtValueWrite(p->signal_flag, 1, 0, arena->dma_stream), "handshake_signal_empty");
            AddCounter(Stats().handshake_signals, 1);
        }
        RecordEmptyCallback(NowNs() - t_start, pre_ns, p->d2h_bytes);
        return;
    }
    // Issue the source-row prefetches before the sort/walk so the DRAM/TLB
    // latency of the cold host rows is hidden behind the ~1 us that the sort
    // and segment walk take. The pack then reads the already-requested lines.
    PrefetchHostRows(p->host_base, arena->pairs, pair_count, p->row_bytes);
    const int sort_rc = SortPairsByDstStable(arena->pairs, pair_count, arena->sort_scratch);
    if (sort_rc != 0) {
        Fatal(p, "sort_pairs", sort_rc);
    }

    const int64_t max_piece_slots = kStagingBytesPerSlot / p->row_bytes;
    if (max_piece_slots <= 0) {
        Fatal(p, "staging_rows", -1);
    }
    CheckInjected(p, 3, "injected_pack");

    // Staging is single-buffered per arena. With the handshake a callback can
    // return while its H2D is still reading staging; the next callback on the
    // same copy stream is ordered by its captured value wait, but a callback on
    // a *different* copy stream sharing the overflow arena is not. Wait for the
    // shared DMA stream before refilling staging after a cross-stream switch.
    // Dedicated arenas never take this branch (same stream every time).
    if (arena->last_stream != nullptr && arena->last_stream != p->capture_stream) {
        const uint64_t sync_start = NowNs();
        CheckAcl(p, aclrtSynchronizeStreamWithTimeout(arena->dma_stream, ctx->timeout_ms), "overflow_staging_sync");
        sync_ns += NowNs() - sync_start;
    }
    arena->last_stream = p->handshake ? p->capture_stream : nullptr;

    int64_t staging_offset = 0;
    int64_t segment_count = 0;
    int64_t h2d_bytes = 0;
    size_t pending = 0;
    // >0 when at least one batch/segment submission is in flight since the last
    // chunk-boundary sync (staging bytes must not be overwritten before it).
    int64_t unsynced_submits = 0;
    // Batch H2D is used only with the per-payload handshake: the batch copy is
    // ordered before the callback's aclrtValueWrite on the same DMA stream
    // (verified on A2/CANN 9.3). Without the handshake the callback syncs at the
    // end, and the per-segment loop is kept (batch+sync is not a win there).
    const bool want_batch = p->handshake;
    aclrtMemcpyBatchAttr batch_attr;
    FillBatchAttr(batch_attr, p->acl_device_id);
    size_t attrs_index[1] = {0};
    auto submit_pending = [&](bool need_sync) {
        if (pending > 0) {
            const size_t count = pending;
            pending = 0;
            bool submitted = false;
            if (want_batch && !ctx->batch_disabled.load(std::memory_order_relaxed)) {
                const uint64_t submit_start = NowNs();
                size_t fail_index = static_cast<size_t>(-1);
                const aclError batch_rc =
                    aclrtMemcpyBatchAsync(arena->batch_dsts, arena->batch_maxs, arena->batch_srcs,
                                          arena->batch_sizes, count, &batch_attr, attrs_index, 1, &fail_index,
                                          arena->dma_stream);
                submit_ns += NowNs() - submit_start;
                if (batch_rc == ACL_SUCCESS) {
                    AddCounter(Stats().batch_h2d, 1);
                    submitted = true;
                } else {
                    // Sticky per-context fallback: retry every descriptor with a
                    // plain aclrtMemcpyAsync loop on the same DMA stream (the
                    // writes are idempotent) and stay on the per-segment path.
                    const bool first = !ctx->batch_disabled.exchange(true, std::memory_order_relaxed);
                    if (first) {
                        LogLine("[hisparse][hosttask] batch h2d failed rc=%d fail_index=%zu count=%zu; "
                                "falling back to per-segment memcpyAsync\n",
                                static_cast<int>(batch_rc), fail_index, count);
                    }
                }
            }
            if (!submitted) {
                if (want_batch) {
                    AddCounter(Stats().batch_fallbacks, 1);
                }
                for (size_t i = 0; i < count; ++i) {
                    const uint64_t submit_start = NowNs();
                    CheckAcl(p, aclrtMemcpyAsync(arena->batch_dsts[i], arena->batch_maxs[i], arena->batch_srcs[i],
                                                 arena->batch_sizes[i], ACL_MEMCPY_HOST_TO_DEVICE,
                                                 arena->dma_stream),
                             "h2d");
                    submit_ns += NowNs() - submit_start;
                }
            }
            unsynced_submits = 1;
        }
        if (need_sync && unsynced_submits > 0) {
            // >1 MiB staging chunk reuse: wait for every earlier batch/segment
            // before its pinned staging bytes are overwritten. In handshake mode
            // this is the only callback-side sync on the normal path; the final
            // chunk still ends with the value-write signal.
            const uint64_t sync_start = NowNs();
            CheckAcl(p, aclrtSynchronizeStreamWithTimeout(arena->dma_stream, ctx->timeout_ms), "h2d_sync");
            sync_ns += NowNs() - sync_start;
            unsynced_submits = 0;
        }
    };
    const int walk_rc = ForEachSegment(
        arena->pairs, pair_count, p->hot_block, p->hot_stride_bytes, p->row_bytes, max_piece_slots,
        [&](const DecodeSegment &segment, const Layout &layout, int block_shift) -> int {
            const int64_t span = segment.slots * p->row_bytes;
            if (segment.slot_begin + segment.slots > p->hot_rows) {
                Fatal(p, "segment_slot_range", segment.slot_begin);
            }
            // Every segment is address-contiguous by construction: its staging
            // bytes are exactly the cache bytes it lands in one DMA, never a gap.
            if (StageSpanBytes(layout, block_shift, segment.slot_begin, segment.slots) != span) {
                Fatal(p, "segment_span", span);
            }
            if (staging_offset + span > arena->staging_capacity) {
                submit_pending(true);
                staging_offset = 0;
            }
            CheckInjected(p, 4, "injected_h2d");
            const uint64_t pack_start = NowNs();
            if (PackSegmentPairsCoalesced(arena->staging + staging_offset, span, arena->pairs,
                                          segment.pair_begin, segment.pair_end, segment.slot_begin,
                                          segment.slots, p->host_base, p->host_rows, p->row_bytes) != 0) {
                Fatal(p, "pack_segment", segment.slot_begin);
            }
            pack_ns += NowNs() - pack_start;
            uint8_t *dst = p->hot_base + SlotBytesAt(layout, block_shift, segment.slot_begin);
            arena->batch_dsts[pending] = dst;
            arena->batch_srcs[pending] = arena->staging + staging_offset;
            arena->batch_sizes[pending] = static_cast<size_t>(span);
            arena->batch_maxs[pending] = static_cast<size_t>(span);
            ++pending;
            if (pending >= kMaxBatchDescriptors) {
                // The descriptor arrays are consumed inside the API call and can
                // be reused for the next batch on the same DMA stream; no sync
                // is needed between consecutive batch calls.
                submit_pending(false);
            }
            staging_offset += AlignUp(span, kPinnedAlign);
            h2d_bytes += span;
            ++segment_count;
            return 0;
        });
    if (walk_rc != 0) {
        Fatal(p, "segment_walk", walk_rc);
    }
    submit_pending(false);
    // Completion:
    //  * handshake: signal on the DMA stream after all H2D batches. The captured
    //    value wait on the copy stream releases the upstream
    //    _layer_ready_event.record()/attention after every H2D write; the
    //    callback returns without blocking on the DMA stream. The signal is
    //    ordered after the batch copies on the same DMA stream and must be
    //    issued on EVERY non-Fatal exit path (empty plan above, normal end
    //    here), otherwise the captured wait would block forever. A failed batch
    //    is retried per-segment above; a signal failure is fatal (_Exit via
    //    CheckAcl) rather than a silent hang.
    //  * fallback: wait for all H2D work before returning; the HOST task then
    //    blocks the copy stream, ordering the upstream ready event/attention.
    if (p->handshake) {
        const uint64_t signal_start = NowNs();
        CheckAcl(p, aclrtValueWrite(p->signal_flag, 1, 0, arena->dma_stream), "handshake_signal");
        submit_ns += NowNs() - signal_start;
        AddCounter(Stats().handshake_signals, 1);
    } else if (unsynced_submits > 0) {
        const uint64_t sync_start = NowNs();
        CheckAcl(p, aclrtSynchronizeStreamWithTimeout(arena->dma_stream, ctx->timeout_ms), "h2d_sync");
        sync_ns += NowNs() - sync_start;
    }
    RecordCallback(NowNs() - t_start, pre_ns, pack_ns, submit_ns, sync_ns, segment_count, pair_count, p->d2h_bytes,
                   h2d_bytes);
}

void RunHostTask(HostTaskPayload *p) noexcept
{
    if (p == nullptr || p->ctx == nullptr || p->arena == nullptr) {
        return;
    }
    StreamArena *arena = p->arena;
    InFlightGuard flight(p);
    const uint64_t t_start = NowNs();
    if (p->handshake && p->marker_event != nullptr) {
        // Arm the watchdog before any early exit/Fatal: the marker event is
        // recorded by the graph after this payload's value wait, so it stays
        // NOT_READY until the wait is released (or forever if the signal/DMA is
        // lost).
        p->watchdog_armed_ns.store(t_start, std::memory_order_relaxed);
    }

    // ACL callback threads start without a current context. aclrtGetDevice can
    // still report a device id on such a thread (observed on CANN 9.3), so the
    // context query, not the device query, decides whether aclrtSetDevice is
    // needed; skipping it makes the first ACL call fail with
    // ACL_ERROR_RT_CONTEXT_NULL (107002). Query the current context/device on
    // every callback: callback threads may be shared with other runtime work
    // that changes the active device without notifying this library.
    aclrtContext current_context = nullptr;
    const aclError context_rc = aclrtGetCurrentContext(&current_context);
    const bool has_context = (context_rc == ACL_SUCCESS && current_context != nullptr);
    int32_t previous_device = -1;
    const aclError get_device_rc = aclrtGetDevice(&previous_device);
    bool restore_device = false;
    if (!has_context) {
        CheckAcl(p, aclrtSetDevice(p->acl_device_id), "set_device");
    } else if (get_device_rc != ACL_SUCCESS || previous_device != p->acl_device_id) {
        CheckAcl(p, aclrtSetDevice(p->acl_device_id), "set_device");
        if (get_device_rc == ACL_SUCCESS) {
            restore_device = true;
        }
    }
    DeviceRestore device_restore{previous_device, restore_device};

    // Capture-period guard, queried once per payload. On A2/CANN 9.3 a captured
    // HOST task does not execute during capture and aclmdlRICaptureGetInfo
    // returns NONE during replay; if a platform ever did run it while capturing,
    // it would be the first execution of this payload and we abort instead of
    // writing garbage into the hot cache or silently skipping every replay.
    if (!p->guard_checked.load(std::memory_order_relaxed)) {
        aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
        aclmdlRI model_ri = nullptr;
        const aclError info_rc = aclmdlRICaptureGetInfo(p->capture_stream, &status, &model_ri);
        if (info_rc == ACL_SUCCESS && status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
            AddCounter(Stats().guard_skips, 1);
            Fatal(p, "capture_callback_executed", static_cast<int64_t>(status));
        }
        if (info_rc != ACL_SUCCESS) {
            AddCounter(Stats().guard_query_errors, 1);
        } else {
            p->guard_checked.store(true, std::memory_order_relaxed);
        }
    }

    std::lock_guard<std::mutex> arena_lock(arena->mutex);
    RunHostTaskLocked(p, t_start);
}

void HostTaskCallback(void *args) noexcept
{
    RunHostTask(static_cast<HostTaskPayload *>(args));
}

int PrepareImpl(int device_id, int64_t max_rows, int64_t max_topk, int32_t timeout_ms)
{
    if (device_id < 0 || max_rows <= 0 || max_topk <= 0) {
        return -1;
    }
    if (max_rows > std::numeric_limits<int64_t>::max() / max_topk) {
        return -1;
    }
    const int64_t pair_capacity = max_rows * max_topk;
    if (pair_capacity > kMaxPairCapacity) {
        return 0;
    }
    if (timeout_ms <= 0) {
        timeout_ms = kDefaultTimeoutMs;
    }
    EnsureWatchdogStarted();
    std::lock_guard<std::mutex> lock(GlobalMutex());
    auto &contexts = Contexts();
    auto found = contexts.find(device_id);
    if (found != contexts.end()) {
        HostTaskContext *ctx = found->second.get();
        if (max_rows <= ctx->max_rows && max_topk <= ctx->max_topk) {
            return 1;
        }
        // Growing reallocates every arena; only safe before any graph is
        // captured or while nothing can run a callback.
        if (!ctx->graphs.empty() || Stats().in_flight.load(std::memory_order_relaxed) != 0) {
            return 0;
        }
        // A callback may have returned with its H2D still in flight; drain the
        // DMA streams before reallocating arenas.
        if (!SyncAllArenas(ctx)) {
            return 0;
        }
        DestroyContextResources(ctx);
        ctx->max_rows = max_rows;
        ctx->max_topk = max_topk;
        ctx->pair_capacity = pair_capacity;
        ctx->timeout_ms = timeout_ms;
        if (!CreateContextResources(ctx)) {
            contexts.erase(found);
            return 0;
        }
        return 1;
    }
    auto ctx = std::make_unique<HostTaskContext>();
    ctx->device_id = static_cast<int32_t>(device_id);
    // OH-07: the target device is the caller's device_id (the torch device index
    // equals the ACL logical device id inside the visible-device set), not
    // whatever device happens to be current when prepare runs. The caller is
    // responsible for invoking this while the target device is current (the
    // Python bridge uses torch.npu.device(device)); CreateContextResources binds
    // the target device for every allocation.
    ctx->acl_device_id = static_cast<int32_t>(device_id);
    ctx->max_rows = max_rows;
    ctx->max_topk = max_topk;
    ctx->pair_capacity = pair_capacity;
    ctx->timeout_ms = timeout_ms;
    if (!CreateContextResources(ctx.get())) {
        return 0;
    }
    contexts.emplace(ctx->device_id, std::move(ctx));
    return 1;
}

int EnqueueImpl(void *stream_ptr, int device_id, uint64_t host_ptr, uint64_t hot_ptr, uint64_t source_ptr,
                uint64_t destination_ptr, uint64_t counts_ptr, int64_t rows, int64_t topk, int64_t row_bytes,
                int64_t hot_block, int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows,
                int64_t hot_bytes, int64_t attention_block_stride)
{
    GlobalStats &stats = Stats();
    Layout layout{};
    if (ValidateTaskGeometry(stream_ptr, host_ptr, hot_ptr, source_ptr, destination_ptr, counts_ptr, rows, topk,
                             row_bytes, hot_block, hot_stride_bytes, hot_rows, host_rows, hot_bytes,
                             attention_block_stride, layout) != 0) {
        AddCounter(stats.enqueue_geometry_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    (void)layout;

    // OH-07: the recording must run on the prepared target device. Check it
    // before querying capture, so a mismatch returns DEVICE_MISMATCH instead of
    // a capture-query error or a silent device override.
    {
        int32_t current_device = -1;
        if (aclrtGetDevice(&current_device) != ACL_SUCCESS || current_device != static_cast<int32_t>(device_id)) {
            AddCounter(stats.enqueue_device_mismatch, 1);
            return GATHER_ROW_DECODE_HOST_TASK_STATUS_DEVICE_MISMATCH;
        }
    }
    aclrtStream stream = static_cast<aclrtStream>(stream_ptr);
    aclmdlRICaptureStatus capture_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    const aclError capture_rc = aclmdlRICaptureGetInfo(stream, &capture_status, &model_ri);
    if (capture_rc != ACL_SUCCESS || capture_status == ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED) {
        AddCounter(stats.enqueue_capture_failed, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURE_QUERY_FAILED;
    }
    if (capture_status != ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
        AddCounter(stats.enqueue_not_capturing, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_NOT_CAPTURING;
    }
    if (model_ri == nullptr) {
        AddCounter(stats.enqueue_capture_failed, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURE_QUERY_FAILED;
    }

    std::lock_guard<std::mutex> lock(GlobalMutex());
    auto &contexts = Contexts();
    auto found = contexts.find(static_cast<int32_t>(device_id));
    if (found == contexts.end()) {
        AddCounter(stats.enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    HostTaskContext *ctx = found->second.get();
    const int64_t pair_bound = rows * topk;
    if (rows > ctx->max_rows || topk > ctx->max_topk || pair_bound > ctx->pair_capacity) {
        AddCounter(stats.enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    // OH-07: ctx->acl_device_id is the prepared target (= device_id, verified
    // above); never override it with the current ACL device.
    const int32_t acl_device = ctx->acl_device_id;
    StreamArena *arena = AssignArenaLocked(ctx, stream);
    if (arena == nullptr) {
        AddCounter(stats.enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    // Allocate a per-payload plan queue: pinned mirror for the pre-recorded D2H
    // MEMCPY tasks and a done event waited on by the copy stream. Slots are not
    // reused while a graph is live; exhaustion returns budget_rejected.
    PlanMirror *mirror = nullptr;
    for (int i = 0; i < kPayloadSlots; ++i) {
        if (!ctx->mirrors[i].used) {
            mirror = &ctx->mirrors[i];
            break;
        }
    }
    if (mirror == nullptr) {
        AddCounter(stats.enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    mirror->used = true;

    auto &graphs = ctx->graphs;
    auto graph_it = graphs.find(model_ri);
    if (graph_it == graphs.end()) {
        auto entry = std::make_unique<GraphEntry>();
        entry->ctx = ctx;
        entry->model_ri = model_ri;
        GraphEntry *raw_entry = entry.get();
        graph_it = graphs.emplace(model_ri, std::move(entry)).first;
        const aclError register_rc = aclmdlRIDestroyRegisterCallback(model_ri, &GraphDestroyed, raw_entry);
        if (register_rc != ACL_SUCCESS) {
            graphs.erase(graph_it);
            mirror->used = false;
            AddCounter(stats.enqueue_register_failed, 1);
            return GATHER_ROW_DECODE_HOST_TASK_STATUS_REGISTER_FAILED;
        }
        LogLine("[hisparse][hosttask] graph armed model_ri=%llu device=%d max_rows=%lld topk=%lld\n",
                static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(model_ri)),
                static_cast<int>(ctx->acl_device_id), static_cast<long long>(ctx->max_rows),
                static_cast<long long>(ctx->max_topk));
    }
    GraphEntry *graph = graph_it->second.get();

    auto payload = std::make_unique<HostTaskPayload>();
    payload->ctx = ctx;
    payload->arena = arena;
    payload->host_base = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(host_ptr));
    payload->hot_base = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(hot_ptr));
    payload->source = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(source_ptr));
    payload->destination = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(destination_ptr));
    payload->counts = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(counts_ptr));
    payload->mirror_counts = mirror->counts;
    payload->mirror_source = mirror->source;
    payload->mirror_destination = mirror->destination;
    payload->signal_flag = mirror->signal_flag;
    payload->marker_event = mirror->marker_event;
    payload->handshake = false;
    const size_t counts_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
    const size_t plan_bytes = static_cast<size_t>(rows * topk) * sizeof(int32_t);
    payload->d2h_bytes = static_cast<int64_t>(counts_bytes + 2 * plan_bytes);
    payload->rows = rows;
    payload->top_k = topk;
    payload->host_rows = host_rows;
    payload->hot_rows = hot_rows;
    payload->row_bytes = row_bytes;
    payload->hot_block = hot_block;
    payload->hot_stride_bytes = hot_stride_bytes;
    payload->hot_bytes = hot_bytes;
    payload->capture_stream = stream;
    payload->acl_device_id = acl_device;
    graph->payloads.push_back(std::move(payload));
    HostTaskPayload *raw_payload = graph->payloads.back().get();
    // Pre-record the plan D2H on the capture stream before the HOST task, so
    // every replay copies this step's in-place plan into the payload's pinned
    // mirror before the callback runs (no host-side D2H or D2H sync in callback).
    // The payload stays owned by the graph on any failure from here on: the
    // captured MEMCPY/HOST tasks reference its mirror/event until graph destroy.
    // Handshake prologue: clear this payload's device flag before the D2H/HOST
    // tasks on every replay (also protects a reused slot from a stale 1 after an
    // aborted replay). If the runtime rejects value tasks, handshake stays false
    // and the callback falls back to the DMA stream synchronize.
    bool handshake = raw_payload->signal_flag != nullptr &&
                     aclrtValueWrite(raw_payload->signal_flag, 0, 0, stream) == ACL_SUCCESS;
    aclError record_rc = aclrtMemcpyAsync(mirror->counts, counts_bytes, raw_payload->counts, counts_bytes,
                                          ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (record_rc == ACL_SUCCESS) {
        record_rc = aclrtMemcpyAsync(mirror->source, plan_bytes, raw_payload->source, plan_bytes,
                                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    }
    if (record_rc == ACL_SUCCESS) {
        record_rc = aclrtMemcpyAsync(mirror->destination, plan_bytes, raw_payload->destination, plan_bytes,
                                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    }
    if (record_rc != ACL_SUCCESS) {
        LogLine("[hisparse][hosttask] enqueue d2h record failed rc=%d\n", static_cast<int>(record_rc));
        AddCounter(stats.enqueue_launch_failed, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_LAUNCH_FAILED;
    }
    const aclError launch_rc = aclrtLaunchHostFunc(stream, &HostTaskCallback, raw_payload);
    if (launch_rc != ACL_SUCCESS) {
        LogLine("[hisparse][hosttask] enqueue launch failed rc=%d\n", static_cast<int>(launch_rc));
        AddCounter(stats.enqueue_launch_failed, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_LAUNCH_FAILED;
    }
    // The copy stream waits (after the HOST task) on this payload's flag, which
    // the callback writes on the DMA stream after its H2D submissions. Both the
    // upstream _layer_ready_event.record() and the attention consumer therefore
    // run after every H2D write, without the callback blocking on the DMA stream.
    // A rejected capture falls back to the callback-side stream synchronize.
    if (handshake) {
        const aclError wait_rc = aclrtValueWait(raw_payload->signal_flag, 1, ACL_STREAM_WAIT_VALUE_GEQ, stream);
        if (wait_rc == ACL_SUCCESS) {
            raw_payload->handshake = true;
            AddCounter(stats.enqueue_handshake, 1);
            // Watchdog marker: a captured RECORD_EXTERNAL node after the wait.
            // The host can query its record status; NOT_READY means the wait has
            // not been released yet. If the runtime rejects the record, keep the
            // handshake but leave the payload unmonitored (marker_event=null).
            if (raw_payload->marker_event != nullptr) {
                const aclError marker_rc =
                    aclrtRecordEventWithFlag(raw_payload->marker_event, stream, ACL_EVENT_RECORD_EXTERNAL);
                if (marker_rc != ACL_SUCCESS) {
                    LogLine("[hisparse][hosttask] capture watchdog marker failed rc=%d; continuing unmonitored\n",
                            static_cast<int>(marker_rc));
                    raw_payload->marker_event = nullptr;
                }
            }
        } else {
            LogLine("[hisparse][hosttask] capture value wait failed rc=%d; callback sync fallback\n",
                    static_cast<int>(wait_rc));
        }
    }
    AddCounter(stats.enqueue_armed, 1);
    return GATHER_ROW_DECODE_HOST_TASK_STATUS_ARMED;
}

int RunImpl(void *stream_ptr, int device_id, uint64_t host_ptr, uint64_t hot_ptr, uint64_t source_ptr,
            uint64_t destination_ptr, uint64_t counts_ptr, int64_t rows, int64_t topk, int64_t row_bytes,
            int64_t hot_block, int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows, int64_t hot_bytes,
            int64_t attention_block_stride)
{
    Layout layout{};
    if (ValidateTaskGeometry(stream_ptr, host_ptr, hot_ptr, source_ptr, destination_ptr, counts_ptr, rows, topk,
                             row_bytes, hot_block, hot_stride_bytes, hot_rows, host_rows, hot_bytes,
                             attention_block_stride, layout) != 0) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED;
    }
    int32_t current_device = -1;
    if (aclrtGetDevice(&current_device) != ACL_SUCCESS || current_device != static_cast<int32_t>(device_id)) {
        AddCounter(Stats().enqueue_device_mismatch, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_DEVICE_MISMATCH;
    }
    aclrtStream stream = static_cast<aclrtStream>(stream_ptr);
    aclmdlRICaptureStatus capture_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    const aclError capture_rc = aclmdlRICaptureGetInfo(stream, &capture_status, &model_ri);
    if (capture_rc != ACL_SUCCESS || capture_status == ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED) {
        AddCounter(Stats().enqueue_capture_failed, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURE_QUERY_FAILED;
    }
    if (capture_status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURING;
    }

    std::unique_lock<std::mutex> lock(GlobalMutex());
    auto &contexts = Contexts();
    auto found = contexts.find(static_cast<int32_t>(device_id));
    if (found == contexts.end()) {
        AddCounter(Stats().enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    HostTaskContext *ctx = found->second.get();
    if (rows > ctx->max_rows || topk > ctx->max_topk || rows * topk > ctx->pair_capacity) {
        AddCounter(Stats().enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    StreamArena *arena = AssignArenaLocked(ctx, stream);
    if (arena == nullptr || arena->direct_counts == nullptr || arena->direct_source == nullptr ||
        arena->direct_destination == nullptr) {
        AddCounter(Stats().enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
    const size_t counts_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
    const size_t plan_bytes = static_cast<size_t>(rows * topk) * sizeof(int32_t);
    HostTaskPayload payload;
    payload.ctx = ctx;
    payload.arena = arena;
    payload.host_base = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(host_ptr));
    payload.hot_base = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(hot_ptr));
    payload.source = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(source_ptr));
    payload.destination = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(destination_ptr));
    payload.counts = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(counts_ptr));
    payload.mirror_counts = arena->direct_counts;
    payload.mirror_source = arena->direct_source;
    payload.mirror_destination = arena->direct_destination;
    payload.d2h_bytes = static_cast<int64_t>(counts_bytes + 2 * plan_bytes);
    payload.rows = rows;
    payload.top_k = topk;
    payload.host_rows = host_rows;
    payload.hot_rows = hot_rows;
    payload.row_bytes = row_bytes;
    payload.hot_block = hot_block;
    payload.hot_stride_bytes = hot_stride_bytes;
    payload.hot_bytes = hot_bytes;
    payload.capture_stream = stream;
    payload.acl_device_id = ctx->acl_device_id;
    payload.handshake = false;
    payload.guard_checked.store(true, std::memory_order_relaxed);
    (void)layout;
    InFlightGuard flight(&payload);
    lock.unlock();

    DeviceScope scope(ctx->acl_device_id);
    if (!scope.ok) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_DEVICE_MISMATCH;
    }
    const uint64_t t_start = NowNs();
    std::lock_guard<std::mutex> arena_lock(arena->mutex);
    aclError rc = aclrtMemcpyAsync(arena->direct_counts, counts_bytes, payload.counts, counts_bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (rc == ACL_SUCCESS) {
        rc = aclrtMemcpyAsync(arena->direct_source, plan_bytes, payload.source, plan_bytes,
                              ACL_MEMCPY_DEVICE_TO_HOST, stream);
    }
    if (rc == ACL_SUCCESS) {
        rc = aclrtMemcpyAsync(arena->direct_destination, plan_bytes, payload.destination, plan_bytes,
                              ACL_MEMCPY_DEVICE_TO_HOST, stream);
    }
    if (rc == ACL_SUCCESS) {
        rc = aclrtSynchronizeStreamWithTimeout(stream, ctx->timeout_ms);
    }
    if (rc != ACL_SUCCESS) {
        AddCounter(Stats().errors, 1);
        LogLine("[hisparse][hosttask] direct plan d2h failed rc=%d\n", static_cast<int>(rc));
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_RUN_FAILED;
    }
    RunHostTaskLocked(&payload, t_start);
    return GATHER_ROW_DECODE_HOST_TASK_STATUS_DONE;
}

}  // namespace

}  // namespace hosttask
}  // namespace gather_row
}  // namespace vllm_ascend

extern "C" {

int gather_row_decode_host_task_abi_version(void)
{
    return GATHER_ROW_DECODE_HOST_TASK_ABI_VERSION;
}

int gather_row_decode_host_task_stat_field_count(void)
{
    return GATHER_ROW_DECODE_STAT_FIELD_COUNT;
}

int gather_row_decode_host_task_prepare(int device_id, int64_t max_rows, int64_t max_topk, int32_t timeout_ms)
{
    try {
        return vllm_ascend::gather_row::hosttask::PrepareImpl(device_id, max_rows, max_topk, timeout_ms);
    } catch (...) {
        return -1;
    }
}

int gather_row_decode_host_task_enqueue(void *stream, int device_id, uint64_t host_ptr, uint64_t hot_ptr,
                                        uint64_t source_ptr, uint64_t destination_ptr, uint64_t counts_ptr,
                                        int64_t rows, int64_t topk, int64_t row_bytes, int64_t hot_block,
                                        int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows,
                                        int64_t hot_bytes, int64_t attention_block_stride)
{
    try {
        return vllm_ascend::gather_row::hosttask::EnqueueImpl(
            stream, device_id, host_ptr, hot_ptr, source_ptr, destination_ptr, counts_ptr, rows, topk, row_bytes,
            hot_block, hot_stride_bytes, hot_rows, host_rows, hot_bytes, attention_block_stride);
    } catch (...) {
        vllm_ascend::gather_row::hosttask::AddCounter(
            vllm_ascend::gather_row::hosttask::Stats().enqueue_budget_rejected, 1);
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED;
    }
}

int gather_row_decode_host_task_run(void *stream, int device_id, uint64_t host_ptr, uint64_t hot_ptr,
                                    uint64_t source_ptr, uint64_t destination_ptr, uint64_t counts_ptr,
                                    int64_t rows, int64_t topk, int64_t row_bytes, int64_t hot_block,
                                    int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows,
                                    int64_t hot_bytes, int64_t attention_block_stride)
{
    try {
        return vllm_ascend::gather_row::hosttask::RunImpl(
            stream, device_id, host_ptr, hot_ptr, source_ptr, destination_ptr, counts_ptr, rows, topk, row_bytes,
            hot_block, hot_stride_bytes, hot_rows, host_rows, hot_bytes, attention_block_stride);
    } catch (...) {
        return GATHER_ROW_DECODE_HOST_TASK_STATUS_RUN_FAILED;
    }
}

int gather_row_decode_host_task_stats(int64_t *out, int64_t capacity)
{
    using namespace vllm_ascend::gather_row::hosttask;
    if (out == nullptr || capacity < GATHER_ROW_DECODE_STAT_FIELD_COUNT) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(GlobalMutex());
    GlobalStats &s = Stats();
    int64_t graphs_live = 0;
    int64_t payloads_live = 0;
    int64_t retired_payloads = 0;
    int64_t arenas = 0;
    int64_t pinned_bytes = 0;
    for (const auto &entry : Contexts()) {
        HostTaskContext *ctx = entry.second.get();
        graphs_live += static_cast<int64_t>(ctx->graphs.size());
        for (const auto &graph : ctx->graphs) {
            payloads_live += static_cast<int64_t>(graph.second->payloads.size());
        }
        retired_payloads += ctx->retired_payloads;
        arenas += static_cast<int64_t>(ctx->arenas.size());
        pinned_bytes += ctx->pinned_bytes;
    }
    out[GATHER_ROW_DECODE_STAT_CALLBACKS] = s.callbacks.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_EMPTY_CALLBACKS] = s.empty_callbacks.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_GUARD_SKIPS] = s.guard_skips.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_GUARD_QUERY_ERRORS] = s.guard_query_errors.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ERRORS] = s.errors.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_D2H_BYTES] = s.d2h_bytes.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_H2D_BYTES] = s.h2d_bytes.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_SEGMENTS] = s.segments.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ACTIVE_PAIRS] = s.active_pairs.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_MAX_ACTIVE_PAIRS] = s.max_active_pairs.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_MAX_SEGMENTS] = s.max_segments.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_ARMED] = s.enqueue_armed.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_NOT_CAPTURING] = s.enqueue_not_capturing.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_GEOMETRY_REJECTED] =
        s.enqueue_geometry_rejected.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_BUDGET_REJECTED] = s.enqueue_budget_rejected.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_REGISTER_FAILED] = s.enqueue_register_failed.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_LAUNCH_FAILED] = s.enqueue_launch_failed.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_CAPTURE_FAILED] = s.enqueue_capture_failed.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_GRAPHS_DESTROYED] = s.graphs_destroyed.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_GRAPHS_LIVE] = graphs_live;
    out[GATHER_ROW_DECODE_STAT_PAYLOADS_LIVE] = payloads_live;
    out[GATHER_ROW_DECODE_STAT_RETIRED_PAYLOADS] = retired_payloads;
    out[GATHER_ROW_DECODE_STAT_ARENAS] = arenas;
    out[GATHER_ROW_DECODE_STAT_PINNED_BYTES] = pinned_bytes;
    out[GATHER_ROW_DECODE_STAT_IN_FLIGHT] = s.in_flight.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_TOTAL_SUM_NS] = s.total_sum_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_TOTAL_MAX_NS] = s.total_max_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_D2H_SUM_NS] = s.d2h_sum_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_D2H_MAX_NS] = s.d2h_max_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_PACK_SUM_NS] = s.pack_sum_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_PACK_MAX_NS] = s.pack_max_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_SUBMIT_SUM_NS] = s.submit_sum_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_SUBMIT_MAX_NS] = s.submit_max_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_SYNC_SUM_NS] = s.sync_sum_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_SYNC_MAX_NS] = s.sync_max_ns.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_HANDSHAKE_SIGNALS] = s.handshake_signals.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_HANDSHAKE] = s.enqueue_handshake.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_ENQUEUE_DEVICE_MISMATCH] = s.enqueue_device_mismatch.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_BATCH_H2D] = s.batch_h2d.load(std::memory_order_relaxed);
    out[GATHER_ROW_DECODE_STAT_BATCH_FALLBACKS] = s.batch_fallbacks.load(std::memory_order_relaxed);
    for (int kind = 0; kind < kHistKinds; ++kind) {
        for (int bucket = 0; bucket < kHistBuckets; ++bucket) {
            out[GATHER_ROW_DECODE_STAT_HIST_TOTAL + kind * kHistBuckets + bucket] =
                static_cast<int64_t>(s.hist[kind][bucket].load(std::memory_order_relaxed));
        }
    }
    return GATHER_ROW_DECODE_STAT_FIELD_COUNT;
}

int gather_row_decode_host_task_graph_info(int64_t *out, int64_t capacity)
{
    using namespace vllm_ascend::gather_row::hosttask;
    if (out == nullptr || capacity < 1) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(GlobalMutex());
    int64_t count = 0;
    for (const auto &entry : Contexts()) {
        count += static_cast<int64_t>(entry.second->graphs.size());
    }
    if (capacity < 1 + 2 * count) {
        return -1;
    }
    out[0] = count;
    int64_t index = 1;
    for (const auto &entry : Contexts()) {
        for (const auto &graph : entry.second->graphs) {
            out[index++] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(graph.second->model_ri));
            out[index++] = static_cast<int64_t>(graph.second->payloads.size());
        }
    }
    return static_cast<int>(index);
}

int gather_row_decode_host_task_task_types(int64_t *out, int64_t capacity)
{
    using namespace vllm_ascend::gather_row::hosttask;
    if (out == nullptr || capacity < kTaskTypeCount) {
        return -1;
    }
    for (int i = 0; i < kTaskTypeCount; ++i) {
        out[i] = 0;
    }
    std::lock_guard<std::mutex> lock(GlobalMutex());
    int64_t total = 0;
    for (const auto &entry : Contexts()) {
        HostTaskContext *ctx = entry.second.get();
        DeviceScope scope(ctx->acl_device_id);
        for (const auto &graph : ctx->graphs) {
            aclmdlRI model_ri = graph.second->model_ri;
            uint32_t task_count = 0;
            aclError rc = aclmdlRIGetTasks(model_ri, nullptr, &task_count);
            if (rc != ACL_SUCCESS) {
                return -1;
            }
            if (task_count == 0) {
                continue;
            }
            std::vector<aclmdlRITask> tasks(static_cast<size_t>(task_count), nullptr);
            uint32_t retrieved = task_count;
            rc = aclmdlRIGetTasks(model_ri, tasks.data(), &retrieved);
            if (rc != ACL_SUCCESS) {
                return -1;
            }
            for (uint32_t i = 0; i < retrieved; ++i) {
                aclmdlRITaskType type = ACL_MODEL_RI_TASK_DEFAULT;
                if (aclmdlRITaskGetType(tasks[static_cast<size_t>(i)], &type) != ACL_SUCCESS) {
                    return -1;
                }
                const int index = static_cast<int>(type);
                if (index >= 0 && index < kTaskTypeCount) {
                    out[index] += 1;
                }
                total += 1;
            }
        }
    }
    return static_cast<int>(total);
}

int gather_row_decode_host_task_release_all(void)
{
    using namespace vllm_ascend::gather_row::hosttask;
    std::lock_guard<std::mutex> lock(GlobalMutex());
    auto &contexts = Contexts();
    for (const auto &entry : contexts) {
        if (!entry.second->graphs.empty()) {
            return 0;
        }
    }
    if (Stats().in_flight.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    // H2D completion is device-side (a done event) now, so a callback may have
    // returned while its DMA is still running. Drain every DMA stream before
    // freeing staging/payload mirrors/events; a failed sync refuses the release
    // instead of freeing memory under a possibly live DMA.
    for (auto &entry : contexts) {
        DeviceScope scope(entry.second->acl_device_id);
        if (!SyncAllArenas(entry.second.get())) {
            LogLine("[hisparse][hosttask] release_all: dma stream sync failed; refusing to free\n");
            return -1;
        }
    }
    for (auto &entry : contexts) {
        DestroyContextResources(entry.second.get());
    }
    contexts.clear();
    return 1;
}

int gather_row_decode_host_task_quiesce(void)
{
    using namespace vllm_ascend::gather_row::hosttask;
    std::lock_guard<std::mutex> lock(GlobalMutex());
    if (Stats().in_flight.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    for (auto &entry : Contexts()) {
        DeviceScope scope(entry.second->acl_device_id);
        if (!SyncAllArenas(entry.second.get())) {
            LogLine("[hisparse][hosttask] quiesce: dma stream sync failed\n");
            return -1;
        }
    }
    return Stats().in_flight.load(std::memory_order_relaxed) == 0 ? 1 : 0;
}

int gather_row_decode_host_task_debug_fail_stage(int stage)
{
    return vllm_ascend::gather_row::hosttask::Stats().debug_fail_stage.exchange(stage);
}

}  // extern "C"
