// SPDX-License-Identifier: Apache-2.0
// Sliced paged KV loader for two-stage cross-layer prefetch (e.g. 60% in o_proj + 40% in MlaPrologV3).
// Batches up to 8 rows per double-buffered UB slot to keep multiple H2D reads in flight per AIV.
#include "kernel_operator.h"

namespace {
enum Source : unsigned { AllReady, HistoryOnly, TailOnly, DescriptorOnly };

constexpr unsigned kPipelineBatch = 8;
constexpr unsigned kQueueDepth = 4;
constexpr unsigned kRowStride = 1024;

struct PagedCopy {
    __gm__ uint8_t* hostK;
    __gm__ uint8_t* hostV;
    __gm__ uint8_t* hotK;
    __gm__ uint8_t* hotV;
    __gm__ int32_t* counts;
    __gm__ int32_t* tokens;
    __gm__ int32_t* slots;
    __gm__ int32_t* pages;
    __gm__ int32_t* stable;
    __gm__ int32_t* lengths;
    GM_ADDR htd;
    __gm__ int32_t* dth;
    unsigned batch, pitch, capacity, pageSize, tableStride, pageColumns, hostBlocks;
    unsigned kBytes, vBytes, tokenColumns, mode;
    unsigned startPct, endPct;
    bool wideHtd;
};

class LoadPagedRowsSlice {
public:
    __aicore__ inline void Run(const PagedCopy& cfg) {
        pipe.InitBuffer(queue, kQueueDepth, kPipelineBatch * kRowStride);
        unsigned prefix = 0;
        const unsigned blocks = AscendC::GetBlockNum();
        const unsigned block = AscendC::GetBlockIdx();
        for (unsigned req = 0; req < cfg.batch; ++req) {
            const int32_t rawStable = cfg.stable[req];
            const int32_t rawLength = cfg.lengths[req];
            const unsigned stable = rawStable > 0 ? static_cast<unsigned>(rawStable) : 0U;
            const unsigned length = rawLength > 0 ? static_cast<unsigned>(rawLength) : 0U;
            if (cfg.mode != TailOnly) {
                const int32_t rawCount = cfg.counts[req];
                const unsigned count = rawCount > 0 ? static_cast<unsigned>(rawCount) : 0U;
                const unsigned begin = (cfg.startPct == 0U) ? 0U : ((count * cfg.startPct) / 100U);
                const unsigned end = (cfg.endPct >= 100U) ? count : ((count * cfg.endPct) / 100U);
                const unsigned sliceCount = (end > begin) ? (end - begin) : 0U;
                const unsigned first = (block + blocks - prefix) % blocks;
                for (unsigned local = first; local < sliceCount; local += blocks) {
                    const unsigned i = begin + local;
                    const unsigned token = static_cast<unsigned>(cfg.tokens[req * cfg.pitch + i]) - 1U;
                    if (cfg.mode == DescriptorOnly || token < stable) {
                        CopyRow(cfg, req, token, static_cast<unsigned>(cfg.slots[req * cfg.pitch + i]) - 1U);
                    }
                }
                prefix = (prefix + sliceCount) % blocks;
            }
            if (cfg.mode == HistoryOnly || cfg.mode == DescriptorOnly) continue;
            const unsigned first = (block + blocks - prefix) % blocks;
            for (unsigned i = first; i < length; i += blocks) {
                const unsigned token = stable + i;
                if (token >= cfg.tokenColumns - 1) continue;
                const unsigned idx = req * cfg.tokenColumns + token + 1;
                const int32_t slot = cfg.wideHtd ? reinterpret_cast<__gm__ int32_t*>(cfg.htd)[idx]
                                                 : reinterpret_cast<__gm__ int16_t*>(cfg.htd)[idx];
                if (slot <= 0 || static_cast<unsigned>(slot) > cfg.capacity) continue;
                if (!cfg.wideHtd && cfg.dth[req * (cfg.capacity + 1) + slot] != static_cast<int32_t>(token + 1)) continue;
                CopyRow(cfg, req, token, static_cast<unsigned>(slot) - 1U);
            }
            prefix = (prefix + length) % blocks;
        }
        FlushCurrent();
        while (pendingHead != pendingTail) {
            DrainOne();
        }
    }

private:
    __aicore__ inline void CopyRow(const PagedCopy& cfg, unsigned req, unsigned token, unsigned slot) {
        unsigned page = token / cfg.pageSize;
        if (page >= cfg.pageColumns || slot >= cfg.capacity) return;
        unsigned physical = static_cast<unsigned>(cfg.pages[req * cfg.tableStride + page]);
        if (physical >= cfg.hostBlocks) return;
        uint64_t src = static_cast<uint64_t>(physical) * cfg.pageSize + token % cfg.pageSize;
        uint64_t dst = static_cast<uint64_t>(req) * cfg.capacity + slot;
        EnqueueCopy(cfg.hostK + src * cfg.kBytes, cfg.hotK + dst * cfg.kBytes, cfg.kBytes);
        // Packed C8 stores latent, RoPE and scales in one row.
        if (cfg.vBytes != 0) {
            EnqueueCopy(cfg.hostV + src * cfg.vBytes, cfg.hotV + dst * cfg.vBytes, cfg.vBytes);
        }
    }

    __aicore__ inline void EnqueueCopy(GM_ADDR source, GM_ADDR dest, unsigned bytes) {
        if (!hasCur) {
            if ((pendingTail - pendingHead) >= kQueueDepth) {
                DrainOne();
            }
            curBuf = queue.AllocTensor<uint8_t>();
            curCount = 0;
            hasCur = true;
        }
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(source);
        AscendC::DataCopyExtParams params{1, bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> padding{};
        AscendC::DataCopyPad(curBuf[curCount * kRowStride], gm, params, padding);
        unsigned slotIdx = pendingTail % kQueueDepth;
        pendingDst[slotIdx][curCount] = dest;
        pendingLen[slotIdx][curCount] = bytes;
        curCount++;
        if (curCount == kPipelineBatch) {
            FlushCurrent();
        }
    }

    __aicore__ inline void FlushCurrent() {
        if (!hasCur || curCount == 0) return;
        queue.EnQue(curBuf);
        unsigned slotIdx = pendingTail % kQueueDepth;
        pendingCounts[slotIdx] = curCount;
        pendingTail++;
        hasCur = false;
        curCount = 0;
    }

    __aicore__ inline void DrainOne() {
        auto local = queue.DeQue<uint8_t>();
        unsigned slotIdx = pendingHead % kQueueDepth;
        unsigned cnt = pendingCounts[slotIdx];
        for (unsigned k = 0; k < cnt; ++k) {
            AscendC::GlobalTensor<uint8_t> gm;
            gm.SetGlobalBuffer(pendingDst[slotIdx][k]);
            AscendC::DataCopyExtParams params{1, pendingLen[slotIdx][k], 0, 0, 0};
            AscendC::DataCopyPad(gm, local[k * kRowStride], params);
        }
        queue.FreeTensor(local);
        pendingHead++;
    }

    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, kQueueDepth> queue;
    AscendC::LocalTensor<uint8_t> curBuf;
    bool hasCur = false;
    unsigned curCount = 0;
    unsigned pendingHead = 0;
    unsigned pendingTail = 0;
    unsigned pendingCounts[kQueueDepth];
    GM_ADDR pendingDst[kQueueDepth][kPipelineBatch];
    unsigned pendingLen[kQueueDepth][kPipelineBatch];
};
} // namespace

extern "C" __global__ __aicore__ void KvPagedPlanLoadSlice(
    GM_ADDR hostK, GM_ADDR hostV, GM_ADDR hotK, GM_ADDR hotV, GM_ADDR counts, GM_ADDR tokens, GM_ADDR slots,
    GM_ADDR pages, GM_ADDR stable, GM_ADDR lengths, GM_ADDR htd, GM_ADDR dth, unsigned batch, unsigned pitch,
    unsigned capacity, unsigned pageSize, unsigned tableStride, unsigned pageColumns, unsigned hostBlocks,
    unsigned kBytes, unsigned vBytes, unsigned tokenColumns, unsigned mode, unsigned startPct, unsigned endPct) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LoadPagedRowsSlice loader;
    loader.Run({
        hostK, hostV, hotK, hotV, reinterpret_cast<__gm__ int32_t*>(counts),
        reinterpret_cast<__gm__ int32_t*>(tokens), reinterpret_cast<__gm__ int32_t*>(slots),
        reinterpret_cast<__gm__ int32_t*>(pages), reinterpret_cast<__gm__ int32_t*>(stable),
        reinterpret_cast<__gm__ int32_t*>(lengths), htd,
        reinterpret_cast<__gm__ int32_t*>(dth), batch, pitch, capacity, pageSize, tableStride,
        pageColumns, hostBlocks, kBytes, vBytes, tokenColumns, mode & 0x7fffffffU,
        startPct, endPct, bool(mode >> 31),
    });
}

extern "C" void launch_kv_paged_plan_load_slice(
    uint8_t* hostK, uint8_t* hostV, uint8_t* hotK, uint8_t* hotV, uint8_t* counts, uint8_t* tokens, uint8_t* slots,
    uint8_t* pages, uint8_t* stable, uint8_t* lengths, uint8_t* htd, uint8_t* dth, unsigned batch, unsigned pitch,
    unsigned capacity, unsigned pageSize, unsigned tableStride, unsigned pageColumns, unsigned hostBlocks,
    unsigned kBytes, unsigned vBytes, unsigned tokenColumns, unsigned mode, unsigned blocks,
    unsigned startPct, unsigned endPct, void* stream) {
    KvPagedPlanLoadSlice<<<blocks, nullptr, stream>>>(hostK, hostV, hotK, hotV, counts, tokens, slots, pages, stable,
        lengths, htd, dth, batch, pitch, capacity, pageSize, tableStride, pageColumns, hostBlocks,
        kBytes, vBytes, tokenColumns, mode, startPct, endPct);
}
