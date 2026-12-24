#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Each phase stripes the caller's request-level plan across its participating AIVs.
// Steady misses are already deduplicated by LIM; per-query counts only
// decide when attention must wait for the Hot rows to become visible.
class Refill {
    const Arguments& a;
    int request = 0, column, pending = 0;
    int stride = copy_sfa_pipeline::Cores * 2;
    int64_t destinations[16];
    bool preCopy, published = false, visible = false;
    __aicore__ inline int Count(int b) const {
        const bool beforeAttention = a.copyAll || a.firstFill[b];
        return beforeAttention == preCopy ? a.copyCounts[b] : 0;
    }
    __aicore__ inline void Normalize() {
        while (request < a.batch && column >= Count(request)) {
            column -= Count(request);
            ++request;
        }
    }
    __aicore__ inline void PublishIfDone() {
        if (!published && request == a.batch && pending == 0) {
            ffts_cross_core_sync(PIPE_MTE3, 0x1 + (15 << 8));
            published = true;
        }
    }
public:
    int budget = 1;
    bool enabled = false, any = false;
    __aicore__ inline Refill(const Arguments& args, int worker, bool pre = false)
        : a(args), column(worker), preCopy(pre) {
        int total = 0;
        for (int b = 0; b < a.batch; ++b) total += Count(b);
        any = total > 0;
        enabled = !pre && any;
        // With at least eight spare cores, 16 idle AIVs can drain a small
        // batch while the others compute. This limit counts aggregate
        // steady rows, independently of the per-request pre-copy gate.
        constexpr int MinIdleCores = 8;
        constexpr int IdleRows = 1024;
        const bool spare = a.queries <= copy_sfa_pipeline::Cores - MinIdleCores;
        budget = total > (spare ? IdleRows : 2048) ? 2 : 1;
        if (enabled && spare && total <= IdleRows) {
            // Partition assigns one query per core in this range. Keep
            // every AIV in the publication barrier, even with no rows.
            const int active = int(a.queries) * 2;
            if (worker < active) {
                request = a.batch;
            } else {
                column -= active;
                stride -= active;
            }
        }
        Normalize();
    }
    __aicore__ inline void Prepare() {
        // Even AIVs without assigned rows must publish once and join the
        // visibility barrier in Finish() before consuming refilled rows.
        if (enabled) PublishIfDone();
        else Finish();
    }
    __aicore__ inline int QueryMisses(int query) const {
        return enabled && !a.firstFill[RequestOf(a, query)] ? a.queryMisses[query] : 0;
    }
    __aicore__ inline void Submit(int rows) {
        using namespace copy_sfa_pipeline;
        if (visible || published) return;
        int loaded = 0;
        asc_lock(PIPE_MTE2, RefillLock);
        while (loaded < rows && request < a.batch) {
            const int64_t p = int64_t(request) * CopyCapacity + column;
            const int src = a.copySources[p];
            const int dst = a.copyDestinations[p];
            int64_t from = CopyOffset(a, true, request, src);
            int64_t to = CopyOffset(a, false, request, dst);
            destinations[loaded] = from >= 0 && to >= 0 ? to : -1;
            if (destinations[loaded] >= 0)
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(RefillBuffer() + loaded * RawPitch,
                    a.dram + from, 1, RowBytes, 0, 0, false, uint8_t(0), uint64_t(0), 0);
            ++loaded;
            column += stride;
            Normalize();
        }
        asc_unlock(PIPE_MTE2, RefillLock);
        pending = loaded;
        PublishIfDone();
    }
    __aicore__ inline void Complete() {
        using namespace copy_sfa_pipeline;
        if (pending) {
            asc_lock(PIPE_MTE3, RefillLock);
            for (int i = 0; i < pending; ++i)
                if (destinations[i] >= 0)
                    cannbotdsl_92::cannbotdsl_copy_ub2gm_align(a.hbm + destinations[i],
                        RefillBuffer() + i * RawPitch, 1, RowBytes, uint8_t(0), uint64_t(0), 0);
            asc_unlock(PIPE_MTE3, RefillLock);
            pending = 0;
        }
        PublishIfDone();
    }
    __aicore__ inline void Finish() {
        if (!any || visible) return;
        Complete();
        while (request < a.batch) { Submit(16); Complete(); }
        PublishIfDone();
        asc_sync_block_wait(PIPE_S, 15);
        visible = true;
    }
};

__aicore__ inline void PrepareRequests(const Arguments& a, int worker) {
    // Only first-fill / large plans publish HBM data before attention.
    // A pure steady batch has no intermediate workspace plan to publish.
    Refill preCopy(a, worker, true);
    if (!preCopy.any) return;
    preCopy.Finish();
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    asc_dci();
}
}
