/**
 * Ascend 950 token-granular copy for GLM-5.x C8 packed MLA cache rows.
 *
 * A row is opaque here.  In the current vLLM-Ascend A5 ABI it contains
 * 512 FP8 latent bytes, 64 BF16 RoPE elements (128 bytes), and four fp32
 * scales: 512 + 64 * 2 + 4 * 4 = 656 bytes. Copying the row byte-for-byte keeps
 * the quantization payload and its scales inseparable.
 *
 * Performance model
 * -----------------
 * The hot path is the DRAM (empty_with_swapped_memory) read of the 656-byte
 * KV payload per token.  A naive per-token read issues one small *random* GM
 * access per row, and the DRAM interconnect / MTE2 engine latency dominates.
 *
 * The general fallback hides that latency with a depth-N MTE2 read queue
 * (TQueBind depth QUEUE_DEPTH) so that many random 656-byte reads are in flight
 * at once, while the MTE3 write of the oldest in-flight row overlaps.  Pairs
 * are walked in the globally-interleaved order (coreIdx + k*usedCoreNum) and are
 * resolved on the fly (FindNextValid skips whole invalid batches), so the copy
 * is byte-for-byte identical to a strict sequential gather (byte_exact=1).
 *
 * No source sorting / coalescing is performed: for the random-source benchmark
 * the physical DRAM offsets are uncorrelated, so reordering would only add an
 * O(n^2) UB scalar pass and a serial GM metadata-read phase with no overlap --
 * exactly what dropped an earlier attempt to ~12 gbps.  Overlapping more
 * in-flight reads is what raises effective bandwidth here.
 *
 * B<=32 and both block tables <=2048 columns use the batched path below:
 * counts/tables/indices are loaded by DMA, valid records are balanced across
 * AIVs, and physically consecutive source rows share a multi-row MTE2 copy.
 * The destination remains indexed; no payload is copied by Scalar.
 *
 * Fallback buffer budget: QUEUE_DEPTH UB buffers of (packedRowBytes padded to 32B) plus
 * two QUEUE_DEPTH-entry address ring buffers.  For QUEUE_DEPTH=2 this is
 * ~1.4 KB of UB, well within the AIV budget.
 */

#include "kernel_operator.h"
#include "vllm_a5_kvcache_scatter_copy_c8_tiling.h"

namespace {
using namespace AscendC;

constexpr uint32_t BLOCK_SIZE = 128;
constexpr uint32_t BLOCK_SHIFT = 7;
constexpr uint32_t BLOCK_MASK = BLOCK_SIZE - 1;
// Number of 656-byte reads kept in flight on the MTE2 engine at once.  At the
// baseline batch (b24, ~92 valid pairs/core) a depth of 2 keeps one read issued
// while the previous row's write overlaps -- matching the reference kernel and
// avoiding the queue-management overhead that depth-16 incurs at small batch.
// Bounded by UB: each buffer is ceil(packedRowBytes/32)*32 bytes, so
// QUEUE_DEPTH * 672 + rings must fit UB.
constexpr uint32_t QUEUE_DEPTH = 2;

// 常见B<=32场景：先批量搬索引/页表，避免每token四次GM标量读。
// payload仍是不透明656B；UB每行672B，只向GM写回656B。
constexpr uint32_t BATCHED_MAX_BATCH = 32;
constexpr uint32_t BATCHED_MAX_TABLE_BLOCKS = 2048;
constexpr uint32_t BATCHED_TILE_ROWS = 16;
constexpr uint32_t BATCHED_ROW_BYTES = 656;
constexpr uint32_t BATCHED_ROW_STRIDE = 672;
constexpr uint64_t INVALID_COPY_OFFSET = static_cast<uint64_t>(-1);
static_assert(BATCHED_TILE_ROWS <= 32, "valid-row mask must fit uint32_t");

class VllmA5BatchedScatterCopyC8Kernel {
public:
    __aicore__ inline VllmA5BatchedScatterCopyC8Kernel(
        TPipe *pipe, const VllmA5KvcacheScatterCopyC8TilingData *tiling)
        : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(
        GM_ADDR hbmKv, GM_ADDR dramKv, GM_ADDR hbmBlockTable,
        GM_ADDR dramBlockTable, GM_ADDR copySrcIds,
        GM_ADDR copyDstSlots, GM_ADDR copyCounts)
    {
        pipe_->InitBuffer(copyQueue_, QUEUE_DEPTH,
            BATCHED_TILE_ROWS * BATCHED_ROW_STRIDE);
        pipe_->InitBuffer(countBuf_, BATCHED_MAX_BATCH * sizeof(int32_t));
        pipe_->InitBuffer(sourceTableBuf_, BATCHED_MAX_TABLE_BLOCKS * sizeof(int32_t));
        pipe_->InitBuffer(destinationTableBuf_, BATCHED_MAX_TABLE_BLOCKS * sizeof(int32_t));
        pipe_->InitBuffer(sourceIdsBuf_, BATCHED_TILE_ROWS * sizeof(int32_t));
        pipe_->InitBuffer(destinationIdsBuf_, QUEUE_DEPTH * BATCHED_TILE_ROWS * sizeof(int32_t));
        counts_ = countBuf_.Get<int32_t>();
        sourceTable_ = sourceTableBuf_.Get<int32_t>();
        destinationTable_ = destinationTableBuf_.Get<int32_t>();
        sourceIds_ = sourceIdsBuf_.Get<int32_t>();
        destinationIds_ = destinationIdsBuf_.Get<int32_t>();
        hbm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmKv));
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dramKv));
        hbmTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hbmBlockTable));
        sourceTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dramBlockTable));
        sourceIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(copySrcIds));
        destinationIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(copyDstSlots));
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(copyCounts));
        m2s_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        s2m2_ = pipe_->AllocEventID<HardEvent::S_MTE2>();
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= tiling_->usedCoreNum) {
            ReleaseEvents();
            return;
        }
        LoadInts(counts_, countsGm_, 0, tiling_->batchSize);
        Fence<HardEvent::MTE2_S>(m2s_);
        uint64_t total = 0;
        for (uint32_t batch = 0; batch < tiling_->batchSize; ++batch) {
            total += Count(batch);
        }
        const uint64_t begin = total * GetBlockIdx() / tiling_->usedCoreNum;
        const uint64_t end = total * (GetBlockIdx() + 1U) / tiling_->usedCoreNum;
        if (begin == end) {
            ReleaseEvents();
            return;
        }

        uint64_t prefix = 0;
        for (uint32_t batch = 0; batch < tiling_->batchSize; ++batch) {
            const uint64_t next = prefix + Count(batch);
            if (begin < next && end > prefix) {
                const uint32_t first = static_cast<uint32_t>(begin > prefix ? begin - prefix : 0);
                const uint32_t last = static_cast<uint32_t>((end < next ? end : next) - prefix);
                ProcessBatch(batch, first, last);
            }
            prefix = next;
            if (prefix >= end) break;
        }
        ReleaseEvents();
    }

private:
    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(m2s_);
        pipe_->ReleaseEventID<HardEvent::S_MTE2>(s2m2_);
    }

    template <HardEvent Event>
    __aicore__ inline void Fence(TEventID id)
    {
        SetFlag<Event>(id);
        WaitFlag<Event>(id);
    }

    __aicore__ inline uint32_t Count(uint32_t batch) const
    {
        const int32_t count = counts_.GetValue(batch);
        return count <= 0 ? 0U : (static_cast<uint32_t>(count) < tiling_->copyCap ?
            static_cast<uint32_t>(count) : tiling_->copyCap);
    }

    __aicore__ inline void LoadInts(
        const LocalTensor<int32_t> &local, const GlobalTensor<int32_t> &global,
        uint64_t offset, uint32_t count)
    {
        const DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(local, global[offset], params, pad);
    }

    __aicore__ inline uint64_t ResolveOffset(
        int32_t token, const LocalTensor<int32_t> &table,
        uint32_t columns, uint32_t physicalBlocks) const
    {
        if (token < 0 || (static_cast<uint32_t>(token) >> BLOCK_SHIFT) >= columns) {
            return INVALID_COPY_OFFSET;
        }
        const int32_t block = table.GetValue(static_cast<uint32_t>(token) >> BLOCK_SHIFT);
        if (block < 0 || static_cast<uint32_t>(block) >= physicalBlocks) {
            return INVALID_COPY_OFFSET;
        }
        return (static_cast<uint64_t>(block) * BLOCK_SIZE +
            (static_cast<uint32_t>(token) & BLOCK_MASK)) * BATCHED_ROW_BYTES;
    }

    __aicore__ inline void ProcessBatch(uint32_t batch, uint32_t first, uint32_t last)
    {
        // 上一批次Scalar已读完页表后才能复用；不等待无关的payload MTE3。
        Fence<HardEvent::S_MTE2>(s2m2_);
        LoadInts(sourceTable_, sourceTableGm_,
            static_cast<uint64_t>(batch) * tiling_->dramMaxBlockNum, tiling_->dramMaxBlockNum);
        LoadInts(destinationTable_, hbmTableGm_,
            static_cast<uint64_t>(batch) * tiling_->hbmMaxBlockNum, tiling_->hbmMaxBlockNum);
        Fence<HardEvent::MTE2_S>(m2s_);
        uint32_t write = 0;
        uint32_t read = 0;
        uint32_t inflight = 0;
        uint32_t lengths[QUEUE_DEPTH] = {};
        uint32_t validRows[QUEUE_DEPTH] = {};
        uint32_t cursor = first;
        while (cursor < last || inflight != 0) {
            if (inflight == QUEUE_DEPTH || cursor == last) {
                CopyOut(read, lengths[read], validRows[read]);
                read = (read + 1U) % QUEUE_DEPTH;
                --inflight;
            } else {
                const uint32_t count = last - cursor < BATCHED_TILE_ROWS ?
                    last - cursor : BATCHED_TILE_ROWS;
                validRows[write] = CopyIn(
                    static_cast<uint64_t>(batch) * tiling_->copyCap + cursor, write, count);
                lengths[write] = count;
                write = (write + 1U) % QUEUE_DEPTH;
                ++inflight;
                cursor += count;
            }
        }
    }

    __aicore__ inline void CopyRun(
        const LocalTensor<uint8_t> &local, uint32_t first, uint32_t count, uint64_t source)
    {
        const DataCopyExtParams params{static_cast<uint16_t>(count), BATCHED_ROW_BYTES, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad<uint8_t, PaddingMode::Normal>(
            local[first * BATCHED_ROW_STRIDE], source_[source], params, pad);
    }

    __aicore__ inline uint32_t CopyIn(uint64_t metadata, uint32_t buffer, uint32_t count)
    {
        Fence<HardEvent::S_MTE2>(s2m2_);
        LoadInts(sourceIds_, sourceIdsGm_, metadata, count);
        LoadInts(destinationIds_[buffer * BATCHED_TILE_ROWS], destinationIdsGm_, metadata, count);
        Fence<HardEvent::MTE2_S>(m2s_);
        LocalTensor<uint8_t> local = copyQueue_.AllocTensor<uint8_t>();
        uint32_t valid = 0;
        uint32_t runFirst = 0;
        uint32_t runCount = 0;
        uint64_t runSource = 0;
        for (uint32_t row = 0; row < count; ++row) {
            const uint64_t src = ResolveOffset(sourceIds_.GetValue(row), sourceTable_,
                tiling_->dramMaxBlockNum, tiling_->dramPhysicalBlockCount);
            if (runCount != 0 && src == runSource + runCount * BATCHED_ROW_BYTES) {
                ++runCount;
            } else {
                if (runCount != 0) CopyRun(local, runFirst, runCount, runSource);
                runFirst = row;
                runSource = src;
                runCount = src == INVALID_COPY_OFFSET ? 0U : 1U;
            }
            if (src != INVALID_COPY_OFFSET) valid |= 1U << row;
        }
        if (runCount != 0) CopyRun(local, runFirst, runCount, runSource);
        copyQueue_.EnQue<uint8_t>(local);
        return valid;
    }

    __aicore__ inline void CopyOut(uint32_t buffer, uint32_t count, uint32_t valid)
    {
        LocalTensor<uint8_t> local = copyQueue_.DeQue<uint8_t>();
        const DataCopyExtParams params{1, BATCHED_ROW_BYTES, 0, 0, 0};
        for (uint32_t row = 0; row < count; ++row) {
            if ((valid & (1U << row)) == 0) continue;
            const uint64_t dst = ResolveOffset(destinationIds_.GetValue(buffer * BATCHED_TILE_ROWS + row),
                destinationTable_, tiling_->hbmMaxBlockNum, tiling_->hbmPhysicalBlockCount);
            if (dst != INVALID_COPY_OFFSET) {
                DataCopyPad<uint8_t, PaddingMode::Normal>(hbm_[dst], local[row * BATCHED_ROW_STRIDE], params);
            }
        }
        copyQueue_.FreeTensor(local);
    }

    TPipe *pipe_;
    const VllmA5KvcacheScatterCopyC8TilingData *tiling_;
    TEventID m2s_, s2m2_;
    TBuf<QuePosition::VECCALC> countBuf_, sourceTableBuf_, destinationTableBuf_;
    TBuf<QuePosition::VECCALC> sourceIdsBuf_, destinationIdsBuf_;
    LocalTensor<int32_t> counts_, sourceTable_, destinationTable_, sourceIds_, destinationIds_;
    GlobalTensor<uint8_t> hbm_, source_;
    GlobalTensor<int32_t> hbmTableGm_, sourceTableGm_, sourceIdsGm_, destinationIdsGm_, countsGm_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, QUEUE_DEPTH> copyQueue_;
};

class VllmA5KvcacheScatterCopyC8Kernel {
public:
    __aicore__ inline VllmA5KvcacheScatterCopyC8Kernel(
        TPipe *pipe,
        const VllmA5KvcacheScatterCopyC8TilingData *tiling)
        : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(
        GM_ADDR hbmKv,
        GM_ADDR dramKv,
        GM_ADDR hbmBlockTable,
        GM_ADDR dramBlockTable,
        GM_ADDR copySrcIds,
        GM_ADDR copyDstSlots,
        GM_ADDR copyCounts)
    {
        coreIdx_ = GetBlockIdx();
        const uint32_t packedBufferBytes =
            (tiling_->packedRowBytes + 31U) & ~31U;
        pipe_->InitBuffer(copyQueue_, QUEUE_DEPTH, packedBufferBytes);
        pipe_->InitBuffer(srcAddrBuf_, QUEUE_DEPTH * sizeof(uint64_t));
        pipe_->InitBuffer(dstAddrBuf_, QUEUE_DEPTH * sizeof(uint64_t));
        srcAddr_ = srcAddrBuf_.Get<uint64_t>();
        dstAddr_ = dstAddrBuf_.Get<uint64_t>();
        hbmKvGm_.SetGlobalBuffer((__gm__ uint8_t *)hbmKv);
        dramKvGm_.SetGlobalBuffer((__gm__ uint8_t *)dramKv);
        hbmBlockTableGm_.SetGlobalBuffer((__gm__ int32_t *)hbmBlockTable);
        dramBlockTableGm_.SetGlobalBuffer((__gm__ int32_t *)dramBlockTable);
        copySrcIdsGm_.SetGlobalBuffer((__gm__ int32_t *)copySrcIds);
        copyDstSlotsGm_.SetGlobalBuffer((__gm__ int32_t *)copyDstSlots);
        copyCountsGm_.SetGlobalBuffer((__gm__ int32_t *)copyCounts);
    }

    __aicore__ inline void Process()
    {
        cachedBatch_ = static_cast<uint32_t>(-1);
        cachedCount_ = 0;
        uint64_t next = FindNextValid(coreIdx_);
        uint32_t w = 0;
        uint32_t r = 0;
        uint32_t inflight = 0;
        // Invalid pairs must not consume a queue slot. Keep searching even
        // when the queue is empty: later pairs may still be valid.
        while (inflight > 0 || next < tiling_->totalPairSlots) {
            if (inflight == QUEUE_DEPTH || next >= tiling_->totalPairSlots) {
                CopyAddress out;
                out.sourceByteOffset = srcAddr_.GetValue(r);
                out.destinationByteOffset = dstAddr_.GetValue(r);
                CopyOut(out);
                r = (r + 1U) % QUEUE_DEPTH;
                --inflight;
                continue;
            }
            CopyAddress in;
            if (Resolve(next, in)) {
                srcAddr_.SetValue(w, in.sourceByteOffset);
                dstAddr_.SetValue(w, in.destinationByteOffset);
                CopyIn(in);
                ++inflight;
                w = (w + 1U) % QUEUE_DEPTH;
            }
            next = FindNextValid(next + tiling_->usedCoreNum);
        }
    }

private:
    struct CopyAddress {
        uint64_t sourceByteOffset = 0;
        uint64_t destinationByteOffset = 0;
    };

    // Smallest owned flat index >= start, stepping by usedCoreNum.
    __aicore__ inline uint64_t FirstOwnedAtOrAfter(uint64_t start) const
    {
        if (start <= coreIdx_) {
            return coreIdx_;
        }
        const uint64_t distance = start - coreIdx_;
        const uint64_t steps =
            (distance + tiling_->usedCoreNum - 1) / tiling_->usedCoreNum;
        return coreIdx_ + steps * tiling_->usedCoreNum;
    }

    // Next owned & valid flat pair at or after flatPair.  Invalid batches are
    // skipped wholesale (once copyIndex >= count for a batch, no owned slot in
    // that batch can be valid, so jump to the next batch's first owned slot).
    __aicore__ inline uint64_t FindNextValid(uint64_t flatPair)
    {
        while (flatPair < tiling_->totalPairSlots) {
            const uint32_t batch =
                static_cast<uint32_t>(flatPair / tiling_->copyCap);
            const uint32_t copyIndex = static_cast<uint32_t>(
                flatPair - static_cast<uint64_t>(batch) * tiling_->copyCap);
            if (batch != cachedBatch_) {
                cachedCount_ = copyCountsGm_.GetValue(batch);
                if (cachedCount_ < 0) {
                    cachedCount_ = 0;
                } else if (cachedCount_ >
                           static_cast<int32_t>(tiling_->copyCap)) {
                    cachedCount_ = static_cast<int32_t>(tiling_->copyCap);
                }
                cachedDramTableBase_ =
                    static_cast<uint64_t>(batch) * tiling_->dramMaxBlockNum;
                cachedHbmTableBase_ =
                    static_cast<uint64_t>(batch) * tiling_->hbmMaxBlockNum;
                cachedBatch_ = batch;
            }
            if (copyIndex < static_cast<uint32_t>(cachedCount_)) {
                return flatPair;
            }
            flatPair = FirstOwnedAtOrAfter(
                (static_cast<uint64_t>(batch) + 1) * tiling_->copyCap);
        }
        return tiling_->totalPairSlots;
    }

    __aicore__ inline bool Resolve(
        uint64_t flatPair, CopyAddress &address)
    {
        // FindNextValid refreshed the row bases; flatPair already is the
        // flattened metadata offset, so no per-pair division is needed here.
        const uint64_t metadataOffset = flatPair;
        const int32_t sourceToken = copySrcIdsGm_.GetValue(metadataOffset);
        const int32_t destinationSlot = copyDstSlotsGm_.GetValue(metadataOffset);
        if (sourceToken < 0 || destinationSlot < 0) {
            return false;
        }
        const uint32_t sourceBlockColumn =
            static_cast<uint32_t>(sourceToken) >> BLOCK_SHIFT;
        const uint32_t destinationBlockColumn =
            static_cast<uint32_t>(destinationSlot) >> BLOCK_SHIFT;
        if (sourceBlockColumn >= tiling_->dramMaxBlockNum ||
            destinationBlockColumn >= tiling_->hbmMaxBlockNum) {
            return false;
        }
        const int32_t sourceBlock = dramBlockTableGm_.GetValue(
            cachedDramTableBase_ + sourceBlockColumn);
        const int32_t destinationBlock = hbmBlockTableGm_.GetValue(
            cachedHbmTableBase_ + destinationBlockColumn);
        if (sourceBlock < 0 ||
            static_cast<uint32_t>(sourceBlock) >=
                tiling_->dramPhysicalBlockCount ||
            destinationBlock < 0 ||
            static_cast<uint32_t>(destinationBlock) >=
                tiling_->hbmPhysicalBlockCount) {
            return false;
        }
        const uint64_t sourceRow =
            static_cast<uint64_t>(sourceBlock) * BLOCK_SIZE +
            (static_cast<uint32_t>(sourceToken) & BLOCK_MASK);
        const uint64_t destinationRow =
            static_cast<uint64_t>(destinationBlock) * BLOCK_SIZE +
            (static_cast<uint32_t>(destinationSlot) & BLOCK_MASK);
        address.sourceByteOffset = sourceRow * tiling_->packedRowBytes;
        address.destinationByteOffset =
            destinationRow * tiling_->packedRowBytes;
        return true;
    }

    __aicore__ inline void CopyIn(const CopyAddress &address)
    {
        LocalTensor<uint8_t> local = copyQueue_.AllocTensor<uint8_t>();
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyExtParams params{1, tiling_->packedRowBytes, 0, 0, 0};
        // dramKv may be backed by torch_npu.empty_with_swapped_memory.
        DataCopyPad<uint8_t, PaddingMode::Normal>(
            local, dramKvGm_[address.sourceByteOffset], params, pad);
        copyQueue_.EnQue<uint8_t>(local);
    }

    __aicore__ inline void CopyOut(const CopyAddress &address)
    {
        LocalTensor<uint8_t> local = copyQueue_.DeQue<uint8_t>();
        DataCopyExtParams params{1, tiling_->packedRowBytes, 0, 0, 0};
        DataCopyPad<uint8_t, PaddingMode::Normal>(
            hbmKvGm_[address.destinationByteOffset], local, params);
        copyQueue_.FreeTensor(local);
    }

private:
    TPipe *pipe_;
    const VllmA5KvcacheScatterCopyC8TilingData *tiling_;
    uint32_t coreIdx_ = 0;
    uint32_t cachedBatch_ = static_cast<uint32_t>(-1);
    int32_t cachedCount_ = 0;
    uint64_t cachedDramTableBase_ = 0;
    uint64_t cachedHbmTableBase_ = 0;
    LocalTensor<uint64_t> srcAddr_;
    LocalTensor<uint64_t> dstAddr_;
    GlobalTensor<uint8_t> hbmKvGm_;
    GlobalTensor<uint8_t> dramKvGm_;
    GlobalTensor<int32_t> hbmBlockTableGm_;
    GlobalTensor<int32_t> dramBlockTableGm_;
    GlobalTensor<int32_t> copySrcIdsGm_;
    GlobalTensor<int32_t> copyDstSlotsGm_;
    GlobalTensor<int32_t> copyCountsGm_;
    TBuf<QuePosition::VECCALC> srcAddrBuf_;
    TBuf<QuePosition::VECCALC> dstAddrBuf_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, QUEUE_DEPTH> copyQueue_;
};

} // namespace

extern "C" __global__ __aicore__ void vllm_a5_kvcache_scatter_copy_c8(
    GM_ADDR hbmKv,
    GM_ADDR dramKv,
    GM_ADDR hbmBlockTable,
    GM_ADDR dramBlockTable,
    GM_ADDR copySrcIds,
    GM_ADDR copyDstSlots,
    GM_ADDR copyCounts,
    GM_ADDR hbmKvOut,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)hbmKvOut;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(VllmA5KvcacheScatterCopyC8TilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (tilingData.batchSize <= BATCHED_MAX_BATCH &&
        tilingData.hbmMaxBlockNum <= BATCHED_MAX_TABLE_BLOCKS &&
        tilingData.dramMaxBlockNum <= BATCHED_MAX_TABLE_BLOCKS) {
        VllmA5BatchedScatterCopyC8Kernel op(&pipe, &tilingData);
        op.Init(hbmKv, dramKv, hbmBlockTable, dramBlockTable,
            copySrcIds, copyDstSlots, copyCounts);
        op.Process();
        return;
    }
    // 保留大batch/超大页表的原通用路径，不扩大UB至无界大小。
    VllmA5KvcacheScatterCopyC8Kernel op(&pipe, &tilingData);
    op.Init(
        hbmKv, dramKv, hbmBlockTable, dramBlockTable,
        copySrcIds, copyDstSlots, copyCounts);
    op.Process();
}
