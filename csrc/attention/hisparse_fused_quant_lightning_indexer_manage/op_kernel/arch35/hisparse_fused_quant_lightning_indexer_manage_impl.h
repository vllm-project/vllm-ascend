/** A5 C8 Lightning Indexer with HiSparse block-table management. */
#include "kernel_operator.h"
#include "lim_simt_config.h"
#include "hisparse_fused_quant_lightning_indexer_manage_tiling.h"
#include "hisparse_fused_quant_lightning_indexer_manage_qli.h"
#include "lim_cache_budget.h"
#include "lim_pool_contract.h"
#include "lim_first_fill.h"
#include "lim_payload_layout.h"
#include "lim_request_contract.h"
#include "lim_request_limits.h"
#include "hisparse_fused_quant_lightning_indexer_manage_hit_sort_vf.h"
#include "hisparse_fused_quant_lightning_indexer_manage_sort.h"
#include "hisparse_fused_quant_lightning_indexer_manage_union.h"

namespace {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void SyncPipes()
{
    const event_t eventId = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

using lim_request_limits::MIXED_FIRST_FILL;
using lim_request_limits::MIXED_STEADY;
constexpr uint16_t METADATA_READY = 4;

constexpr uint32_t TABLE_TILE = 256U;
constexpr uint32_t SCAN_GROUP = 64U;
constexpr uint32_t BITMAP_BUFFER_BLOCKS = 8192U;
constexpr uint32_t RAW_MASK_WORDS = 8U;
constexpr uint32_t BITMAP_WORD_BITS = fused_quant_li_manage_workspace::BITMAP_WORD_BITS;

struct BlockMatches {
    uint32_t count = 0U;
    uint32_t begin = 0U;
    uint32_t end = 0U;
};

template <bool MatchNull>
__simd_vf__ inline void CompactBlockColumns(
    __ubuf__ uint32_t *matches, __ubuf__ int32_t *ids, __ubuf__ uint32_t *masks,
    int32_t nullBlock, uint32_t groups)
{
    MicroAPI::MaskReg all = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::ClearSpr<SpecialPurposeReg::AR>();
    MicroAPI::UnalignRegForStore alignOut;
    for (uint32_t group = 0U; group < groups; ++group) {
        const uint32_t offset = group * SCAN_GROUP;
        MicroAPI::RegTensor<int32_t> blockIds;
        MicroAPI::RegTensor<int32_t> columns;
        MicroAPI::LoadAlign<int32_t, MicroAPI::LoadDist::DIST_NORM>(blockIds, ids + offset);
        MicroAPI::Arange(columns, static_cast<int32_t>(offset));
        MicroAPI::MaskReg keep;
        MicroAPI::Compares<int32_t, CMPMODE::EQ>(keep, blockIds, nullBlock, all);
        if constexpr (MatchNull) {
            MicroAPI::StoreAlign<uint32_t, MicroAPI::MaskDist::DIST_NORM>(masks + group * RAW_MASK_WORDS, keep);
        } else {
            MicroAPI::Xor(keep, keep, all, all);
        }
        MicroAPI::RegTensor<uint32_t> compact;
        MicroAPI::Squeeze<uint32_t, MicroAPI::GatherMaskMode::STORE_REG>(
            compact, (MicroAPI::RegTensor<uint32_t>&)columns, keep);
        MicroAPI::StoreUnAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(matches, compact, alignOut);
    }
    MicroAPI::StoreUnAlignPost(matches, alignOut);
}

// B32 predicates carry one valid bit per nibble.
__aicore__ inline uint32_t PackBlockMask(uint32_t bits)
{
    bits &= 0x11111111U;
    bits = (bits | (bits >> 3U)) & 0x03030303U;
    bits = (bits | (bits >> 6U)) & 0x000f000fU;
    return (bits | (bits >> 12U)) & 0xffU;
}

// The resident scan produces the bitmap from the same comparison used for
// count and interval detection. The hot scan only needs the statistics.
template <bool MatchNull>
__aicore__ inline BlockMatches ScanBlocks(
    GlobalTensor<int32_t> table, uint32_t count, int32_t nullBlock,
    LocalTensor<int32_t> ids, LocalTensor<uint32_t> matches,
    GlobalTensor<uint32_t> bitmap, LocalTensor<uint32_t> bitmapBuffer, LocalTensor<uint32_t> masks)
{
    BlockMatches result;
    for (uint32_t start = 0U; start < count; start += TABLE_TILE) {
        const uint32_t remaining = count - start;
        const uint32_t tileCount = remaining < TABLE_TILE ? remaining : TABLE_TILE;
        const uint32_t valid = tileCount & ~(SCAN_GROUP - 1U);
        const uint32_t bufferBlock = start % BITMAP_BUFFER_BLOCKS;
        auto bitmapTile = bitmapBuffer[bufferBlock / BITMAP_WORD_BITS];
        if (valid != 0U) {
            DataCopyPad(ids, table[start], {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0},
                        {false, 0, 0, 0});
            SyncPipes<HardEvent::MTE2_V>();
            asc_vf_call<CompactBlockColumns<MatchNull>>(
                (__ubuf__ uint32_t *)matches.GetPhyAddr(), (__ubuf__ int32_t *)ids.GetPhyAddr(),
                (__ubuf__ uint32_t *)masks.GetPhyAddr(), nullBlock, valid / SCAN_GROUP);
            SyncPipes<HardEvent::V_S>();
            const uint32_t matched = static_cast<uint32_t>(GetSpr<SpecialPurposeReg::AR>() / sizeof(uint32_t));
            if (matched != 0U) {
                if (result.count == 0U) result.begin = start + matches.GetValue(0U);
                result.count += matched;
                result.end = start + matches.GetValue(matched - 1U) + 1U;
            }
            if constexpr (MatchNull) {
                for (uint32_t word = 0U; word < valid / BITMAP_WORD_BITS; ++word) {
                    if (matched == 0U || matched == valid) {
                        bitmapTile.SetValue(word, matched == 0U ? 0U : ~0U);
                        continue;
                    }
                    const uint32_t offset = word * 4U;
                    bitmapTile.SetValue(word, PackBlockMask(masks.GetValue(offset)) |
                        (PackBlockMask(masks.GetValue(offset + 1U)) << 8U) |
                        (PackBlockMask(masks.GetValue(offset + 2U)) << 16U) |
                        (PackBlockMask(masks.GetValue(offset + 3U)) << 24U));
                }
            }
            SyncPipes<HardEvent::S_V>();
            SyncPipes<HardEvent::V_MTE2>();
        }
        uint64_t tail = 0U;
        for (uint32_t i = valid; i < tileCount; ++i) {
            const uint32_t column = start + i;
            if ((table.GetValue(column) == nullBlock) == MatchNull) {
                if (result.count == 0U) result.begin = column;
                ++result.count;
                result.end = column + 1U;
                if constexpr (MatchNull) tail |= uint64_t(1) << (i - valid);
            }
        }
        if constexpr (MatchNull) {
            if (tileCount > valid) {
                bitmapTile.SetValue(valid / BITMAP_WORD_BITS, static_cast<uint32_t>(tail));
                if (tileCount - valid > BITMAP_WORD_BITS)
                    bitmapTile.SetValue(valid / BITMAP_WORD_BITS + 1U, static_cast<uint32_t>(tail >> 32U));
            }
            const uint32_t bufferedBlocks = bufferBlock + tileCount;
            if (bufferedBlocks == BITMAP_BUFFER_BLOCKS || start + tileCount == count) {
                const uint16_t bytes = static_cast<uint16_t>(
                    ((bufferedBlocks + BITMAP_WORD_BITS - 1U) / BITMAP_WORD_BITS) * sizeof(uint32_t));
                SyncPipes<HardEvent::S_MTE3>();
                DataCopyPad(bitmap[(start - bufferBlock) / BITMAP_WORD_BITS], bitmapBuffer, {1, bytes, 0, 0});
                SyncPipes<HardEvent::MTE3_S>();
            }
        }
    }
    return result;
}

// Derive the continuous/dense dispatch from the public block tables.
__aicore__ inline void PrepareMetadata(
    GM_ADDR residentAddr, GM_ADDR hotAddr, GM_ADDR queryEndsAddr,
    GM_ADDR keyLengthsAddr, GM_ADDR firstFillAddr, GM_ADDR entriesAddr,
    GM_ADDR lengthAddr, GM_ADDR capacityAddr, GM_ADDR stateAddr, GM_ADDR mixedAddr, GM_ADDR startAddr,
    GM_ADDR bitmapAddr, const HisparseFusedQuantLightningIndexerManageTilingData &t, TPipe &pipe)
{
    const uint32_t lane = GetBlockIdx();
    if (lane >= t.batchSize) {
        return;
    }

    GlobalTensor<int32_t> resident, hot, lengths, capacities, states, mixed, starts;
    GlobalTensor<uint32_t> bitmap;
    bitmap.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(bitmapAddr));
    resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(residentAddr));
    hot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hotAddr));
    lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lengthAddr));
    capacities.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(capacityAddr));
    states.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(stateAddr));
    mixed.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mixedAddr));
    starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(startAddr));
    const auto *ends = reinterpret_cast<__gm__ const int32_t *>(queryEndsAddr);
    const auto *keyLengths = reinterpret_cast<__gm__ const int32_t *>(keyLengthsAddr);
    const auto *fills = reinterpret_cast<__gm__ const int32_t *>(firstFillAddr);
    const auto *entries = reinterpret_cast<__gm__ const int32_t *>(entriesAddr);

    TBuf<TPosition::VECCALC> idsBuf, matchesBuf, outputBuf, bitmapBuf, masksBuf;
    pipe.InitBuffer(idsBuf, TABLE_TILE * sizeof(int32_t));
    pipe.InitBuffer(matchesBuf, TABLE_TILE * sizeof(uint32_t));
    pipe.InitBuffer(outputBuf, 40U * sizeof(int32_t));
    pipe.InitBuffer(bitmapBuf, BITMAP_BUFFER_BLOCKS / BITMAP_WORD_BITS * sizeof(uint32_t));
    pipe.InitBuffer(masksBuf, TABLE_TILE / SCAN_GROUP * RAW_MASK_WORDS * sizeof(uint32_t));
    auto bitmapBuffer = bitmapBuf.Get<uint32_t>();
    auto masks = masksBuf.Get<uint32_t>();
    auto ids = idsBuf.Get<int32_t>();
    auto matches = matchesBuf.Get<uint32_t>();
    auto output = outputBuf.Get<int32_t>();

    const uint32_t k = t.kvBlockSize;
    const uint32_t blockShift = 63U - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(k));
    for (uint32_t b = lane; b < t.batchSize; b += 2U * t.usedCoreNum) {
        const int32_t q = ends[b] - (b == 0 ? 0 : ends[b - 1]);
        const int32_t actual = keyLengths[b];
        const int32_t fill = fills[b];
        const int32_t entry = entries[b];
        uint32_t length = 0U;
        uint32_t capacity = 0U;
        uint32_t offloadStart = 0U;
        int32_t state = 0;
        int32_t mixedRequest = 0;
        if (q > 0 && q <= static_cast<int32_t>(lim_request_limits::MAX_ROUTES) &&
            actual >= q && static_cast<uint32_t>(actual) <= t.sourceCapacity &&
            entry >= 0 && static_cast<uint32_t>(entry) < t.poolSize && (fill == 0 || fill == 1)) {
            const uint32_t blocks = (static_cast<uint32_t>(actual) + k - 1U) >> blockShift;
            const uint64_t base = static_cast<uint64_t>(b) * t.residentBlocks;
            if (blocks <= t.residentBlocks &&
                ((static_cast<uint32_t>(actual) & (k - 1U)) == 0U ||
                 resident.GetValue(base + blocks - 1U) != t.nullBlock)) {
                const auto offloaded = ScanBlocks<true>(resident[base], blocks, t.nullBlock, ids, matches,
                    bitmap[static_cast<uint64_t>(b) * t.bitmapStrideWords], bitmapBuffer, masks);
                if (offloaded.count == 0U) {
                    state = lim_request_limits::IDENTITY_STATE;
                } else {
                    const auto populated = ScanBlocks<false>(hot[static_cast<uint64_t>(b) * t.hotBlocks],
                        t.hotBlocks, t.nullBlock, ids, matches, bitmap, bitmapBuffer, masks);
                    const uint32_t offloadLength = offloaded.count * k;
                    const uint64_t budget = static_cast<uint64_t>(populated.count) * k;
                    const uint32_t maxTopk = q * lim_request_limits::TOPK;
                    if (populated.end == populated.count && offloadLength < budget &&
                        budget <= lim_cache_budget::MAX_CACHE_TOKENS) {
                        // Dense LI uses the bitmap for both contiguous and scattered pages.
                        length = offloadLength;
                        capacity = static_cast<uint32_t>(budget);
                        state = lim_request_limits::IDENTITY_STATE;
                        mixedRequest = fill == 1 ? MIXED_FIRST_FILL : MIXED_STEADY;
                    } else if (populated.end == populated.count && offloadLength >= lim_request_limits::TOPK &&
                        budget > 0U && budget <= offloadLength && budget <= lim_cache_budget::MAX_CACHE_TOKENS &&
                        (offloadLength <= maxTopk ? budget == offloadLength : budget >= maxTopk)) {
                        length = offloadLength;
                        capacity = static_cast<uint32_t>(budget);
                        if (k >= lim_request_limits::MIN_CONTIGUOUS_KV_BLOCK_SIZE &&
                            offloaded.end - offloaded.begin == offloaded.count &&
                            offloaded.end * k <= static_cast<uint32_t>(actual - q + 1)) {
                            offloadStart = offloaded.begin * k;
                            state = fill == 1 ? lim_request_limits::FIRST_FILL_STATE :
                                               lim_request_limits::STEADY_STATE;
                        } else {
                            state = lim_request_limits::IDENTITY_STATE;
                            mixedRequest = fill == 1 ? MIXED_FIRST_FILL : MIXED_STEADY;
                        }
                    }
                }
            }
        }
        // Separate the UB sources by a DMA block and publish individual GM
        // words so concurrent requests can share a metadata cache line.
        output.SetValue(0U, state);
        output.SetValue(8U, static_cast<int32_t>(length));
        output.SetValue(16U, static_cast<int32_t>(capacity));
        output.SetValue(24U, mixedRequest);
        output.SetValue(32U, static_cast<int32_t>(offloadStart));
        SyncPipes<HardEvent::S_MTE3>();
        DataCopyPad(states[b], output, {1, sizeof(int32_t), 0, 0});
        DataCopyPad(lengths[b], output[8U], {1, sizeof(int32_t), 0, 0});
        DataCopyPad(capacities[b], output[16U], {1, sizeof(int32_t), 0, 0});
        DataCopyPad(mixed[b], output[24U], {1, sizeof(int32_t), 0, 0});
        DataCopyPad(starts[b], output[32U], {1, sizeof(int32_t), 0, 0});
        SyncPipes<HardEvent::MTE3_S>();
    }
    pipe.Reset();
}

constexpr uint32_t BLOCK_SIZE = lim_request_limits::BLOCK_SIZE;
constexpr uint32_t TOPK = lim_request_limits::TOPK;
constexpr uint32_t MISS_CAPACITY = lim_request_limits::MISS_CAPACITY;
constexpr uint32_t MAX_QUERIES_PER_REQUEST = lim_request_limits::MAX_ROUTES;
constexpr uint32_t FIRST_FILL_INLINE_MAX_ROUTES = 4U;
static_assert(MAX_QUERIES_PER_REQUEST * TOPK <= MISS_CAPACITY,
              "wide first-fill route staging exceeds the public miss list");

class NonOffloadPublisher {
public:
    __aicore__ inline void Init(
        TPipe *pipe,
        GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKey,
        GM_ADDR requestState, GM_ADDR mixed, GM_ADDR firstFill, GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool,
        GM_ADDR topkSrcIds, GM_ADDR topkDstSlots, GM_ADDR topkMissCounts,
        GM_ADDR missCounts,
        const HisparseFusedQuantLightningIndexerManageTilingData *tiling)
    {
        queryEnds_.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQuery);
        keyLengths_.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKey);
        states_.SetGlobalBuffer((__gm__ int32_t *)requestState);
        mixed_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mixed));
        firstFill_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(firstFill));
        entries_.SetGlobalBuffer((__gm__ int32_t *)reqPoolEntries);
        pool_.SetGlobalBuffer((__gm__ int32_t *)cacheSlotsPool);
        topkSources_.SetGlobalBuffer((__gm__ int32_t *)topkSrcIds);
        topkDestinations_.SetGlobalBuffer((__gm__ int32_t *)topkDstSlots);
        routeMissCounts_.SetGlobalBuffer((__gm__ int32_t *)topkMissCounts);
        requestMissCounts_.SetGlobalBuffer((__gm__ int32_t *)missCounts);
        pipe_ = pipe;
        tiling_ = tiling;
        pipe_->InitBuffer(fillBuf_, FILL_CHUNK * sizeof(int32_t));
    }

    __aicore__ inline void Process(uint32_t owner, uint32_t owners)
    {
        for (uint32_t batch = owner; batch < tiling_->batchSize;
             batch += owners) {
            const int32_t state = states_.GetValue(batch);
            if (mixed_.GetValue(batch) != 0 || state == lim_request_limits::FIRST_FILL_STATE ||
                state == lim_request_limits::STEADY_STATE) {
                continue;
            }
            uint32_t safeStart = 0U, safeEnd = 0U;
            SafeRouteRange(batch, safeStart, safeEnd);
            int32_t row = -1;
            if (LoadRequest(batch, safeStart, safeEnd, row)) {
                if (firstFill_.GetValue(batch) == 1) {
                    FillRange(pool_[static_cast<uint64_t>(row) * tiling_->sourceCapacity],
                              tiling_->sourceCapacity, lim_pool_contract::INVALID_POOL_SLOT);
                }
                continue;
            }
            for (uint32_t route = safeStart; route < safeEnd; ++route) {
                const uint64_t base = static_cast<uint64_t>(route) * TOPK;
                FillRange(topkSources_[base], TOPK, -1);
                FillRange(topkDestinations_[base], TOPK, -1);
            }
        }
    }

    // Keep compact count tensors single-writer. Adjacent requests share a GM
    // cache line, so scalar writes from multiple AIVs can otherwise lose the
    // first route count at a core boundary.
    __aicore__ inline void PublishCounts()
    {
        for (uint32_t batch = 0; batch < tiling_->batchSize; ++batch) {
            const int32_t state = states_.GetValue(batch);
            if (mixed_.GetValue(batch) != 0 || state == lim_request_limits::FIRST_FILL_STATE ||
                state == lim_request_limits::STEADY_STATE) {
                continue;
            }
            uint32_t safeStart = 0U, safeEnd = 0U;
            SafeRouteRange(batch, safeStart, safeEnd);
            for (uint32_t route = safeStart; route < safeEnd; ++route) {
                routeMissCounts_.SetValue(route, 0);
            }
            requestMissCounts_.SetValue(batch, 0);
        }
    }

    // As in the A3 standard operator, homogeneous non-offload counts can be
    // published with contiguous DMA instead of one scalar GM store per route.
    // This remains single-writer to avoid adjacent-request false sharing.
    __aicore__ inline void PublishHomogeneousCounts()
    {
        constexpr uint32_t CHUNK = 256U;
        pipe_->InitBuffer(zeroCountsBuf_, CHUNK * sizeof(int32_t));
        LocalTensor<int32_t> zeros = zeroCountsBuf_.Get<int32_t>();
        Duplicate(zeros, 0, CHUNK);
        PipeBarrier<PIPE_V>();
        for (uint32_t start = 0U; start < tiling_->totalQueryRows;
             start += CHUNK) {
            const uint32_t valid = tiling_->totalQueryRows - start < CHUNK
                ? tiling_->totalQueryRows - start : CHUNK;
            SyncPipes<HardEvent::V_MTE3>();
            DataCopyPad(routeMissCounts_[start], zeros,
                {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0});
            SyncPipes<HardEvent::MTE3_V>();
        }
        for (uint32_t start = 0U; start < tiling_->batchSize;
             start += CHUNK) {
            const uint32_t valid = tiling_->batchSize - start < CHUNK
                ? tiling_->batchSize - start : CHUNK;
            SyncPipes<HardEvent::V_MTE3>();
            DataCopyPad(requestMissCounts_[start], zeros,
                {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0});
            SyncPipes<HardEvent::MTE3_V>();
        }
    }

private:
    static constexpr uint32_t FILL_CHUNK = 2048U;

    // QLI has already used TPipe. Keep resident fills in an explicitly
    // allocated buffer and finish each store before reusing or resetting it.
    __aicore__ inline void FillRange(
        GlobalTensor<int32_t> destination, uint32_t count, int32_t value)
    {
        LocalTensor<int32_t> buffer = fillBuf_.Get<int32_t>();
        Duplicate(buffer, value, FILL_CHUNK);
        SyncPipes<HardEvent::V_MTE3>();
        for (uint32_t offset = 0; offset < count; offset += FILL_CHUNK) {
            const uint32_t remaining = count - offset;
            const uint16_t bytes = static_cast<uint16_t>(
                (remaining < FILL_CHUNK ? remaining : FILL_CHUNK) * sizeof(int32_t));
            DataCopyPad(destination[offset], buffer, {1, bytes, 0, 0});
        }
        SyncPipes<HardEvent::MTE3_S>();
    }

    __aicore__ inline void SafeRouteRange(
        uint32_t batch, uint32_t &safeStart, uint32_t &safeEnd) const
    {
        int32_t maximum = 0;
        for (uint32_t previous = 0U; previous < batch; ++previous) {
            const int32_t end = queryEnds_.GetValue(previous);
            if (end > maximum) maximum = end;
        }
        const int32_t capacity = static_cast<int32_t>(tiling_->totalQueryRows);
        if (maximum > capacity) maximum = capacity;
        safeStart = static_cast<uint32_t>(maximum);
        const int32_t rawEnd = queryEnds_.GetValue(batch);
        safeEnd = rawEnd > maximum && rawEnd <= capacity
            ? static_cast<uint32_t>(rawEnd) : safeStart;
    }

    __aicore__ inline bool LoadRequest(
        uint32_t batch, uint32_t safeStart, uint32_t safeEnd, int32_t &row)
    {
        const int32_t endValue = queryEnds_.GetValue(batch);
        const int32_t startValue = batch == 0U ? 0 : queryEnds_.GetValue(batch - 1U);
        const int32_t state = states_.GetValue(batch);
        row = entries_.GetValue(batch);
        const int32_t keyLength = keyLengths_.GetValue(batch);
        const bool validRange = startValue >= 0 && endValue > startValue &&
            endValue <= static_cast<int32_t>(tiling_->totalQueryRows) &&
            static_cast<uint32_t>(startValue) == safeStart &&
            static_cast<uint32_t>(endValue) == safeEnd &&
            (batch + 1U != tiling_->batchSize ||
             endValue == static_cast<int32_t>(tiling_->totalQueryRows)) &&
            endValue - startValue <=
                static_cast<int32_t>(MAX_QUERIES_PER_REQUEST);
        return validRange && state == lim_request_limits::IDENTITY_STATE && row >= 0 &&
            row < static_cast<int32_t>(tiling_->poolSize) &&
            keyLength >= endValue - startValue &&
            keyLength <= static_cast<int32_t>(tiling_->sourceCapacity);
    }

    TPipe *pipe_ = nullptr;
    const HisparseFusedQuantLightningIndexerManageTilingData *tiling_ = nullptr;
    TBuf<TPosition::VECCALC> fillBuf_;
    GlobalTensor<int32_t> mixed_;
    GlobalTensor<int32_t> firstFill_;
    TBuf<TPosition::VECCALC> zeroCountsBuf_;
    GlobalTensor<int32_t> queryEnds_;
    GlobalTensor<int32_t> keyLengths_;
    GlobalTensor<int32_t> states_;
    GlobalTensor<int32_t> entries_;
    GlobalTensor<int32_t> pool_;
    GlobalTensor<int32_t> topkSources_;
    GlobalTensor<int32_t> topkDestinations_;
    GlobalTensor<int32_t> routeMissCounts_;
    GlobalTensor<int32_t> requestMissCounts_;
};

class FirstFillPublisher {
public:
    __aicore__ inline void Init(
        TPipe *pipe, GM_ADDR userWorkspace,
        GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKey,
        GM_ADDR offloadSeqLengthsKey, GM_ADDR offloadStarts, GM_ADDR numCacheTokens,
        GM_ADDR requestState, GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool,
        GM_ADDR topkSrcIds, GM_ADDR topkDstSlots, GM_ADDR topkMissCounts,
        GM_ADDR missSrcIds, GM_ADDR missDstSlots, GM_ADDR missCounts,
        const HisparseFusedQuantLightningIndexerManageTilingData *tiling)
    {
        pipe_ = pipe;
        tiling_ = tiling;
        hasLongSource_ = tiling_->sourceCapacity >
            lim_payload_layout::PACKED_SOURCE_CAPACITY;
        metadata_.Init(actualSeqLengthsQuery, actualSeqLengthsKey,
                       offloadSeqLengthsKey, numCacheTokens,
                       requestState, reqPoolEntries, tiling_);
        queryEnds_.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQuery);
        keyLengths_.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKey);
        offloadLengths_.SetGlobalBuffer((__gm__ int32_t *)offloadSeqLengthsKey);
        offloadStarts_.SetGlobalBuffer((__gm__ int32_t *)offloadStarts);
        cacheTokens_.SetGlobalBuffer((__gm__ int32_t *)numCacheTokens);
        states_.SetGlobalBuffer((__gm__ int32_t *)requestState);
        entries_.SetGlobalBuffer((__gm__ int32_t *)reqPoolEntries);
        pool_.SetGlobalBuffer((__gm__ int32_t *)cacheSlotsPool);
        topkSources_.SetGlobalBuffer((__gm__ int32_t *)topkSrcIds);
        topkDestinations_.SetGlobalBuffer((__gm__ int32_t *)topkDstSlots);
        routeMissCounts_.SetGlobalBuffer((__gm__ int32_t *)topkMissCounts);
        missSources_.SetGlobalBuffer((__gm__ int32_t *)missSrcIds);
        missDestinations_.SetGlobalBuffer((__gm__ int32_t *)missDstSlots);
        requestMissCounts_.SetGlobalBuffer((__gm__ int32_t *)missCounts);
        requestStatus_.SetGlobalBuffer(
            (__gm__ int32_t *)(userWorkspace + tiling_->managementWorkspaceOffset));
        routeStatus_.SetGlobalBuffer(
            (__gm__ int32_t *)(userWorkspace + tiling_->managementWorkspaceOffset +
                static_cast<uint64_t>(tiling_->batchSize) *
                    fused_quant_li_manage_workspace::MANAGEMENT_ROW_STRIDE_BYTES));
        pipe_->InitBuffer(topkBuf_, TOPK * sizeof(int32_t));
        pipe_->InitBuffer(slotBuf_, TOPK * sizeof(int32_t));
        pipe_->InitBuffer(sourceBuf_, TOPK * sizeof(int32_t));
        pipe_->InitBuffer(cacheChunkBuf_, CACHE_CHUNK * sizeof(int32_t));
        pipe_->InitBuffer(hashBuf_, 16384U * sizeof(uint32_t));
        // Two high-source tags per byte keep total UB below the 216 KiB
        // limit reserved by the SIMT configuration.
        pipe_->InitBuffer(hashTagBuf_, 8192U * sizeof(uint8_t));
        // Extra pair row permits a four-way hardware merge of up to 8192
        // request misses without touching caller-owned GM output buffers.
        pipe_->InitBuffer(residentBuf_, 16384U * sizeof(int32_t));
        pipe_->InitBuffer(victimBuf_, 8192U * sizeof(int32_t));
        pipe_->InitBuffer(scalarBuf_, 32U);
    }

    __aicore__ inline void Process(uint32_t owner, uint32_t owners)
    {
        for (uint32_t batch = owner; batch < tiling_->batchSize;
             batch += owners) {
            if (states_.GetValue(batch) == lim_request_limits::FIRST_FILL_STATE) {
                ProcessRequest(batch);
            }
        }
    }

    __aicore__ inline void PublishCounts()
    {
        for (uint32_t batch = 0; batch < tiling_->batchSize; ++batch) {
            if (states_.GetValue(batch) != lim_request_limits::FIRST_FILL_STATE) {
                continue;
            }
            uint32_t safeStart = 0U, safeEnd = 0U;
            metadata_.SafeRouteRange(batch, safeStart, safeEnd);
            for (uint32_t route = safeStart; route < safeEnd; ++route) {
                routeMissCounts_.SetValue(
                    route, routeStatus_.GetValue(route * 8U));
            }
            // A single-request launch has no compact-count false sharing.
            // Its owner already published the count directly; avoid reading
            // a staged scalar from workspace for this degenerate batch.
            if (tiling_->batchSize != 1U)
                requestMissCounts_.SetValue(
                    batch, requestStatus_.GetValue(batch * 8U));
        }
    }

private:
    // The reusable DMA staging buffer holds one TopK row at a time.
    static constexpr uint32_t CACHE_CHUNK = TOPK;
    static constexpr uint32_t HASH_CAPACITY = 16384U;
    static constexpr uint32_t HASH_MASK = HASH_CAPACITY - 1U;
    static constexpr uint32_t TOKEN_MASK = lim_payload_layout::SOURCE_MASK;
    static constexpr uint32_t SLOT_SHIFT = lim_payload_layout::SOURCE_BITS;
    static constexpr uint32_t MISS_SLOT = lim_payload_layout::PENDING_MISS_SLOT;
    static constexpr uint32_t HASH_EMPTY = 0xffffffffU;
    static constexpr int32_t WIDE_NO_SOURCE = 0x7fffffff;

    __aicore__ inline uint32_t MinU32(uint32_t left, uint32_t right) const
    {
        return left < right ? left : right;
    }

    __aicore__ inline bool QueryRange(
        uint32_t batch, uint32_t &start, uint32_t &end) const
    {
        const int32_t endValue = queryEnds_.GetValue(batch);
        const int32_t startValue = batch == 0U
            ? 0 : queryEnds_.GetValue(batch - 1U);
        if (startValue < 0 || endValue <= startValue ||
            endValue > static_cast<int32_t>(tiling_->totalQueryRows) ||
            endValue - startValue > static_cast<int32_t>(MAX_QUERIES_PER_REQUEST)) {
            return false;
        }
        start = static_cast<uint32_t>(startValue);
        end = static_cast<uint32_t>(endValue);
        return true;
    }

    __aicore__ inline bool Validate(
        uint32_t batch, uint32_t queryCount, int32_t row,
        uint32_t &offloadStart, uint32_t &offloadEnd, uint32_t &finalLength,
        uint32_t &budget) const
    {
        const int32_t length = offloadLengths_.GetValue(batch);
        const int32_t start = offloadStarts_.GetValue(batch);
        const int32_t finalValue = keyLengths_.GetValue(batch);
        const int32_t cache = cacheTokens_.GetValue(batch);
        if (row < 0 || row >= static_cast<int32_t>(tiling_->poolSize) ||
            length < static_cast<int32_t>(TOPK) || start < 0 ||
            finalValue < static_cast<int32_t>(queryCount) ||
            finalValue > static_cast<int32_t>(tiling_->sourceCapacity) ||
            static_cast<int64_t>(start) + length > finalValue - static_cast<int32_t>(queryCount - 1U) ||
            cache <= 0 || !lim_cache_budget::Valid(
                static_cast<uint32_t>(cache),
                static_cast<uint32_t>(length), queryCount)) {
            return false;
        }
        offloadStart = static_cast<uint32_t>(start);
        offloadEnd = offloadStart + static_cast<uint32_t>(length);
        finalLength = static_cast<uint32_t>(finalValue);
        budget = static_cast<uint32_t>(cache);
        return true;
    }

    __aicore__ inline uint32_t PackHashEntry(uint32_t token, uint32_t slot) const
    {
        return (slot << SLOT_SHIFT) | (token & TOKEN_MASK);
    }

    __aicore__ inline void StoreHashEntry(
        LocalTensor<uint32_t> hash, uint32_t position,
        uint32_t token, uint32_t slot)
    {
        hash.SetValue(position, PackHashEntry(token, slot));
        if (!hasLongSource_) return;
        LocalTensor<uint8_t> tags = hashTagBuf_.Get<uint8_t>();
        const uint32_t byteIndex = position >> 1U;
        const uint32_t shift = (position & 1U) * 4U;
        const uint8_t mask = static_cast<uint8_t>(0xfU << shift);
        const uint8_t prior = tags.GetValue(byteIndex);
        tags.SetValue(byteIndex, static_cast<uint8_t>(
            (prior & static_cast<uint8_t>(~mask)) |
            ((token >> SLOT_SHIFT) << shift)));
    }

    __aicore__ inline uint32_t HashToken(
        uint32_t position, uint32_t entry)
    {
        if (!hasLongSource_) return entry & TOKEN_MASK;
        const uint32_t shift = (position & 1U) * 4U;
        const uint32_t tag =
            (hashTagBuf_.Get<uint8_t>().GetValue(position >> 1U) >> shift) & 0xfU;
        return (tag << SLOT_SHIFT) |
            (entry & TOKEN_MASK);
    }

    __aicore__ inline void InitHash(LocalTensor<uint32_t> hash)
    {
        Duplicate(hash, HASH_EMPTY, HASH_CAPACITY);
        if (hasLongSource_) {
            Duplicate(hashTagBuf_.Get<uint8_t>(), static_cast<uint8_t>(0),
                      HASH_CAPACITY / 2U);
        }
        SyncPipes<HardEvent::V_S>();
    }

    __aicore__ inline bool FindHashPosition(
        LocalTensor<uint32_t> hash, int32_t token,
        uint32_t &position, bool &found)
    {
        position = (static_cast<uint32_t>(token) * 2654435761U) & HASH_MASK;
        for (uint32_t probe = 0; probe < HASH_CAPACITY; ++probe) {
            const uint32_t entry = hash.GetValue(position);
            if (entry != HASH_EMPTY &&
                HashToken(position, entry) == static_cast<uint32_t>(token)) {
                found = true;
                return true;
            }
            if (entry == HASH_EMPTY) {
                found = false;
                return true;
            }
            position = (position + 1U) & HASH_MASK;
        }
        found = false;
        return false;
    }

    __aicore__ inline void LoadTopk(
        uint32_t queryRow, LocalTensor<int32_t> topk)
    {
        DataCopyExtParams copy{1, TOPK * sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(topk, topkSources_[static_cast<uint64_t>(queryRow) * TOPK],
                    copy, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    }

    __aicore__ inline void StoreRange(
        GlobalTensor<int32_t> destination, LocalTensor<int32_t> source,
        uint32_t count)
    {
        DataCopyExtParams copy{
            1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        DataCopyPad<int32_t, PaddingMode::Normal>(destination, source, copy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }

    __aicore__ inline void FillGlobalRange(
        GlobalTensor<int32_t> destination, uint32_t count, int32_t value)
    {
        LocalTensor<int32_t> scratch = cacheChunkBuf_.Get<int32_t>();
        Duplicate(scratch, value, CACHE_CHUNK);
        PipeBarrier<PIPE_V>();
        SyncPipes<HardEvent::V_MTE3>();
        for (uint32_t offset = 0; offset < count; offset += CACHE_CHUNK) {
            const uint32_t length = MinU32(CACHE_CHUNK, count - offset);
            DataCopyExtParams copy{
                1, static_cast<uint32_t>(length * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad<int32_t, PaddingMode::Normal>(destination[offset], scratch, copy);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
        }
    }

    // First-fill owns the complete row. Reuse one immutable invalid block for all
    // disjoint DMA writes and wait only once before installing resident slots.
    __aicore__ inline void ClearFirstFillPool(uint64_t poolBase)
    {
        lim_first_fill::ClearPool(pool_[poolBase], cacheChunkBuf_.Get<int32_t>(),
                                  tiling_->sourceCapacity, CACHE_CHUNK);
    }

    __aicore__ inline void PublishFirstFillDestinations(uint32_t batch, uint32_t budget)
    {
        const uint64_t missBase = static_cast<uint64_t>(batch) * MISS_CAPACITY;
        lim_first_fill::PublishDestinations(missDestinations_[missBase],
            cacheChunkBuf_.Get<int32_t>(), budget, CACHE_CHUNK);
    }

    __aicore__ inline void WriteScalar(
        GlobalTensor<int32_t> destination, int32_t value)
    {
        LocalTensor<int32_t> scalar = scalarBuf_.Get<int32_t>();
        scalar.SetValue(0, value);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyParams one{1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0};
        DataCopyPad(destination, scalar, one);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void WritePool(uint64_t offset, int32_t value)
    {
        // Q1-4 first-fill owns the row: install residents through scalar GM
        // stores, with cache handoffs at the row boundaries instead of one
        // 4-byte DMA and two event waits for every resident.
        pool_.SetValue(offset, value);
    }

    __aicore__ inline void SyncFirstFillPoolCache(uint64_t poolBase)
    {
        // Whole-cache maintenance ignores the address. OUT targets GM and
        // leaves the UB scratch buffers used by the publisher untouched.
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                 DcciDst::CACHELINE_OUT>(pool_[poolBase]);
    }

    __aicore__ inline void WriteRequestStatus(uint32_t batch, int32_t value)
    {
        if (tiling_->batchSize == 1U)
            WriteScalar(requestMissCounts_[batch], value);
        else
            WriteScalar(requestStatus_[batch * 8U], value);
    }

    __aicore__ inline void WriteRouteStatus(uint32_t route, int32_t value)
    {
        WriteScalar(routeStatus_[route * 8U], value);
    }

    __aicore__ inline void MarkError(uint32_t batch)
    {
        uint32_t queryStart = 0U, queryEnd = 0U;
        metadata_.SafeRouteRange(batch, queryStart, queryEnd);
        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        LocalTensor<int32_t> slots = slotBuf_.Get<int32_t>();
        Duplicate(sources, -1, TOPK);
        Duplicate(slots, -1, TOPK);
        SyncPipes<HardEvent::V_S>();
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            const uint64_t base = static_cast<uint64_t>(route) * TOPK;
            StoreRange(topkSources_[base], sources, TOPK);
            StoreRange(topkDestinations_[base], slots, TOPK);
            WriteRouteStatus(route, 0);
        }
        WriteRequestStatus(batch, 0);
    }

    __aicore__ inline bool BuildUnion(
        uint32_t queryStart, uint32_t queryEnd,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t finalLength, uint32_t budget,
        LocalTensor<int32_t> topk, LocalTensor<uint32_t> hash)
    {
        InitHash(hash);
        uint32_t unionCount = 0;
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            LoadTopk(route, topk);
            const uint32_t visible = finalLength - (queryEnd - 1U - route);
            for (uint32_t index = 0; index < TOPK; ++index) {
                const int32_t token = topk.GetValue(index);
                if (token < 0 || static_cast<uint32_t>(token) >= visible) {
                    return false;
                }
                if (static_cast<uint32_t>(token) < offloadStart || static_cast<uint32_t>(token) >= offloadEnd) {
                    continue;
                }
                uint32_t position = 0;
                bool found = false;
                if (!FindHashPosition(hash, token, position, found)) {
                    return false;
                }
                if (!found) {
                    if (unionCount >= budget) {
                        return false;
                    }
                    StoreHashEntry(hash, position,
                        static_cast<uint32_t>(token), MISS_SLOT);
                    ++unionCount;
                }
            }
        }
        return true;
    }

    __aicore__ inline void SortPairsTo(
        LocalTensor<int32_t> sources, LocalTensor<int32_t> slots,
        uint32_t count, LocalTensor<float> sortedPairs,
        LocalTensor<float> scratch)
    {
        const uint32_t aligned = (count + 63U) / 64U * 64U;
        LocalTensor<uint32_t> keys = topkBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> payloads = cacheChunkBuf_.Get<uint32_t>();
        asc_vf_call<fused_quant_li_manage_hit_sort_vf::Pack>(
            (__ubuf__ uint32_t *)keys.GetPhyAddr(),
            (__ubuf__ uint32_t *)payloads.GetPhyAddr(),
            (__ubuf__ uint32_t *)sources.GetPhyAddr(),
            (__ubuf__ uint32_t *)slots.GetPhyAddr(), aligned / 64U);
        PipeBarrier<PIPE_V>();
        SyncPipes<HardEvent::V_S>();
        for (uint32_t index = count; index < aligned; ++index)
            keys.SetValue(index, 0U);
        SyncPipes<HardEvent::S_V>();
        Sort<float, true>(sortedPairs, keys.ReinterpretCast<float>(),
            payloads, scratch, aligned / 32U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MergeSortedChunks(
        LocalTensor<float> input, LocalTensor<float> output,
        uint32_t count)
    {
        const uint32_t chunks = (count + TOPK - 1U) / TOPK;
        if (chunks == 1U) {
            DataCopy(output, input, (count + 31U) / 32U * 64U);
            PipeBarrier<PIPE_V>();
            return;
        }
        MrgSort4Info params;
        params.validBit = (1U << chunks) - 1U;
        params.repeatTimes = 1;
        params.ifExhaustedSuspension = false;
        for (uint32_t chunk = 0U; chunk < 4U; ++chunk)
            params.elementLengths[chunk] = chunk < chunks
                ? MinU32(TOPK, count - chunk * TOPK) : 0U;
        MrgSortSrcList<float> inputs;
        inputs.src1 = input;
        inputs.src2 = input[TOPK * 2U];
        inputs.src3 = input[TOPK * 4U];
        inputs.src4 = input[TOPK * 6U];
        MrgSort<float>(output, inputs, params);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SortSelectedSources(uint32_t count)
    {
        if (count == 0U) return;
        LocalTensor<int32_t> selected = victimBuf_.Get<int32_t>();
        LocalTensor<int32_t> resident = residentBuf_.Get<int32_t>();
        LocalTensor<int32_t> zeroSlots = slotBuf_.Get<int32_t>();
        LocalTensor<float> runs = resident.ReinterpretCast<float>();
        LocalTensor<float> merged = hashBuf_.Get<float>();
        Duplicate(zeroSlots, 0, TOPK);
        PipeBarrier<PIPE_V>();
        for (uint32_t offset = 0U; offset < count; offset += TOPK)
            SortPairsTo(selected[offset], zeroSlots,
                MinU32(TOPK, count - offset), runs[offset * 2U], merged);
        MergeSortedChunks(runs, merged, count);
        asc_vf_call<fused_quant_li_manage_hit_sort_vf::Unpack>(
            (__ubuf__ uint32_t *)resident.GetPhyAddr(),
            (__ubuf__ uint32_t *)selected.GetPhyAddr(),
            (__ubuf__ uint32_t *)merged.GetPhyAddr(),
            (count + 63U) / 64U);
        PipeBarrier<PIPE_V>();
        SyncPipes<HardEvent::V_S>();
    }

    __aicore__ inline void SortCopyList(uint32_t count)
    {
        if (count == 0U) return;
        LocalTensor<int32_t> sources = victimBuf_.Get<int32_t>();
        LocalTensor<int32_t> destinations = residentBuf_.Get<int32_t>();
        LocalTensor<float> runs = hashBuf_.Get<float>();
        LocalTensor<float> merged = destinations.ReinterpretCast<float>();
        LocalTensor<float> scratch = destinations[8192U].ReinterpretCast<float>();
        for (uint32_t offset = 0U; offset < count; offset += TOPK)
            SortPairsTo(sources[offset], destinations[offset],
                MinU32(TOPK, count - offset), runs[offset * 2U], scratch);
        MergeSortedChunks(runs, merged, count);
        asc_vf_call<fused_quant_li_manage_hit_sort_vf::Unpack>(
            (__ubuf__ uint32_t *)sources.GetPhyAddr(),
            (__ubuf__ uint32_t *)hashBuf_.Get<uint32_t>().GetPhyAddr(),
            (__ubuf__ uint32_t *)merged.GetPhyAddr(),
            (count + 63U) / 64U);
        PipeBarrier<PIPE_V>();
        SyncPipes<HardEvent::V_MTE3>();
    }

    __aicore__ inline void PublishCopyList(uint32_t batch, uint32_t count)
    {
        if (count == 0U) return;
        SyncPipes<HardEvent::S_V>();
        SortCopyList(count);
        const uint64_t base = static_cast<uint64_t>(batch) * MISS_CAPACITY;
        StoreRange(missSources_[base], victimBuf_.Get<int32_t>(), count);
        StoreRange(missDestinations_[base], hashBuf_.Get<int32_t>(), count);
    }

    // Q5-Q14 cannot use the four-route 8192-entry hash and sort buffers.
    // Sort each dense LI row in UB, staging only its selected prefix IDs in
    // the caller's destination list. The subsequent merge reads at most one
    // head per route from GM, so no source/slot payload is truncated.
    __aicore__ inline bool StageWideSelectedRoutes(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t finalLength,
        uint32_t counts[MAX_QUERIES_PER_REQUEST])
    {
        const uint64_t missBase = static_cast<uint64_t>(batch) * MISS_CAPACITY;
        LocalTensor<int32_t> topk = topkBuf_.Get<int32_t>();
        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        LocalTensor<int32_t> slots = slotBuf_.Get<int32_t>();
        LocalTensor<float> sorted = residentBuf_.Get<float>();
        LocalTensor<float> scratch = hashBuf_.Get<float>();
        Duplicate(slots, 0, TOPK);
        PipeBarrier<PIPE_V>();
        for (uint32_t localRoute = 0U;
             localRoute < queryEnd - queryStart; ++localRoute) {
            const uint32_t route = queryStart + localRoute;
            const uint32_t visible =
                finalLength - (queryEnd - 1U - route);
            LoadTopk(route, topk);
            uint32_t selected = 0U;
            for (uint32_t index = 0U; index < TOPK; ++index) {
                const int32_t token = topk.GetValue(index);
                if (token < 0 || static_cast<uint32_t>(token) >= visible) return false;
                if (static_cast<uint32_t>(token) < offloadStart || static_cast<uint32_t>(token) >= offloadEnd)
                    continue;
                sources.SetValue(selected++, token);
            }
            counts[localRoute] = selected;
            if (selected == 0U) continue;
            SyncPipes<HardEvent::S_V>();
            // A partial prefix row can contain any number of winners. Use
            // complete SortAll runs, as in wide steady management, rather
            // than passing arbitrary 32-element run counts to Sort.
            const uint32_t sortLength = fused_quant_li_manage_sort::SortLength(selected);
            LocalTensor<uint32_t> keys = topkBuf_.Get<uint32_t>();
            LocalTensor<uint32_t> payloads = cacheChunkBuf_.Get<uint32_t>();
            asc_vf_call<fused_quant_li_manage_hit_sort_vf::Pack>(
                (__ubuf__ uint32_t *)keys.GetPhyAddr(),
                (__ubuf__ uint32_t *)payloads.GetPhyAddr(),
                (__ubuf__ uint32_t *)sources.GetPhyAddr(),
                (__ubuf__ uint32_t *)slots.GetPhyAddr(), sortLength / 64U);
            PipeBarrier<PIPE_V>();
            SyncPipes<HardEvent::V_S>();
            for (uint32_t index = selected; index < sortLength; ++index)
                keys.SetValue(index, 0U);
            SyncPipes<HardEvent::S_V>();
            DataCopy(sorted, keys.ReinterpretCast<float>(), sortLength);
            DataCopy(sorted[sortLength], payloads.ReinterpretCast<float>(), sortLength);
            PipeBarrier<PIPE_V>();
            fused_quant_li_manage_sort::SortAll(sorted, scratch, sortLength);
            asc_vf_call<fused_quant_li_manage_hit_sort_vf::Unpack>(
                (__ubuf__ uint32_t *)sources.GetPhyAddr(),
                (__ubuf__ uint32_t *)slots.GetPhyAddr(),
                (__ubuf__ uint32_t *)sorted.GetPhyAddr(),
                (selected + 63U) / 64U);
            PipeBarrier<PIPE_V>();
            SyncPipes<HardEvent::V_MTE3>();
            StoreRange(missDestinations_[missBase + localRoute * TOPK],
                       sources, selected);
        }
        return true;
    }

    __aicore__ inline void SyncWideFirstFillLists(uint64_t missBase)
    {
        // MTE3 completion does not invalidate scalar GM cache lines. These
        // output tensors are reused across calls and as temporary route rows.
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                 DcciDst::CACHELINE_OUT>(missSources_[missBase]);
    }

    __aicore__ inline void AppendWideSource(
        uint64_t missBase, uint32_t source, uint32_t &written,
        uint32_t &buffered, LocalTensor<int32_t> buffer)
    {
        buffer.SetValue(buffered++, static_cast<int32_t>(source));
        ++written;
        if (buffered == TOPK) {
            StoreRange(missSources_[missBase + written - buffered],
                       buffer, buffered);
            buffered = 0U;
        }
    }

    // The selected union is assembled in source-ID order. The destination
    // list is temporary route storage and the source list becomes the final
    // union-followed-by-fillers copy list. Pool contents stay untouched until
    // the complete selection has been validated.
    __aicore__ inline bool BuildWideSelection(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t finalLength, uint32_t budget,
        uint32_t &unionCount)
    {
        const uint32_t routes = queryEnd - queryStart;
        if (routes <= FIRST_FILL_INLINE_MAX_ROUTES || routes > MAX_QUERIES_PER_REQUEST ||
            budget > MISS_CAPACITY)
            return false;
        uint32_t counts[MAX_QUERIES_PER_REQUEST] = {};
        uint32_t cursors[MAX_QUERIES_PER_REQUEST] = {0U};
        int32_t heads[MAX_QUERIES_PER_REQUEST];
        const uint64_t missBase = static_cast<uint64_t>(batch) * MISS_CAPACITY;
        SyncWideFirstFillLists(missBase);
        if (!StageWideSelectedRoutes(batch, queryStart, queryEnd,
                                     offloadStart, offloadEnd, finalLength, counts))
            return false;
        SyncWideFirstFillLists(missBase);

        for (uint32_t route = 0U; route < routes; ++route)
            heads[route] = counts[route] == 0U ? WIDE_NO_SOURCE :
                missDestinations_.GetValue(missBase + route * TOPK);
        LocalTensor<int32_t> chunk = cacheChunkBuf_.Get<int32_t>();
        uint32_t written = 0U;
        uint32_t buffered = 0U;
        while (true) {
            int32_t next = WIDE_NO_SOURCE;
            for (uint32_t route = 0U; route < routes; ++route)
                if (heads[route] < next) next = heads[route];
            if (next == WIDE_NO_SOURCE) break;
            if (static_cast<uint32_t>(next) < offloadStart || static_cast<uint32_t>(next) >= offloadEnd ||
                written >= budget)
                return false;
            AppendWideSource(missBase, static_cast<uint32_t>(next),
                             written, buffered, chunk);
            for (uint32_t route = 0U; route < routes; ++route) {
                while (heads[route] == next) {
                    ++cursors[route];
                    heads[route] = cursors[route] == counts[route] ?
                        WIDE_NO_SOURCE : missDestinations_.GetValue(
                            missBase + route * TOPK + cursors[route]);
                }
            }
        }
        if (buffered != 0U) {
            StoreRange(missSources_[missBase + written - buffered],
                       chunk, buffered);
            buffered = 0U;
        }
        unionCount = written;
        SyncWideFirstFillLists(missBase);

        // Select the smallest non-union source IDs as fillers. The union is
        // already materialized in GM, so appending fillers cannot overwrite
        // an unread union head.
        uint32_t unionCursor = 0U;
        int32_t unionHead = unionCount == 0U ? WIDE_NO_SOURCE :
            missSources_.GetValue(missBase);
        for (uint32_t source = offloadStart;
             source < offloadEnd && written < budget; ++source) {
            if (unionHead == static_cast<int32_t>(source)) {
                ++unionCursor;
                unionHead = unionCursor == unionCount ? WIDE_NO_SOURCE :
                    missSources_.GetValue(missBase + unionCursor);
                continue;
            }
            AppendWideSource(missBase, source, written, buffered, chunk);
        }
        if (buffered != 0U)
            StoreRange(missSources_[missBase + written - buffered],
                       chunk, buffered);
        SyncWideFirstFillLists(missBase);
        return written == budget;
    }

    __aicore__ inline bool CommitWideFirstFill(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
        uint32_t row, uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget)
    {
        const uint64_t poolBase =
            static_cast<uint64_t>(row) * tiling_->sourceCapacity;
        const uint64_t missBase = static_cast<uint64_t>(batch) * MISS_CAPACITY;
        // Validate the complete immutable COPY list before touching the pool.
        for (uint32_t slot = 0U; slot < budget; ++slot) {
            const int32_t source = missSources_.GetValue(missBase + slot);
            if (static_cast<uint32_t>(source) < offloadStart || static_cast<uint32_t>(source) >= offloadEnd)
                return false;
        }
        SyncFirstFillPoolCache(poolBase);
        ClearFirstFillPool(poolBase);
        for (uint32_t slot = 0U; slot < budget; ++slot) {
            const int32_t source = missSources_.GetValue(missBase + slot);
            // Q5-Q14 may publish up to 32640 residents. A separate four-byte DMA
            // and event wait per slot can stall the other AIVs at SyncAll on
            // a 2M-source request. A3 uses scalar GM stores after the full
            // row clear has completed; retain the existing Q1-Q4 DMA path.
            pool_.SetValue(poolBase + static_cast<uint32_t>(source),
                           static_cast<int32_t>(slot));
        }
        SyncFirstFillPoolCache(poolBase);
        // Scratch destination rows are no longer needed after selection.
        PublishFirstFillDestinations(batch, budget);

        LocalTensor<int32_t> topk = topkBuf_.Get<int32_t>();
        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        LocalTensor<int32_t> slots = slotBuf_.Get<int32_t>();
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            LoadTopk(route, topk);
            uint32_t missCount = 0U;
            for (uint32_t index = 0U; index < TOPK; ++index) {
                const auto source = static_cast<uint32_t>(topk.GetValue(index));
                if (source >= offloadStart && source < offloadEnd) ++missCount;
            }
            uint32_t missCursor = 0U;
            uint32_t hitCursor = missCount;
            for (uint32_t index = 0U; index < TOPK; ++index) {
                const uint32_t source =
                    static_cast<uint32_t>(topk.GetValue(index));
                const bool isMiss = source >= offloadStart && source < offloadEnd;
                const uint32_t output = isMiss ? missCursor++ : hitCursor++;
                sources.SetValue(output, static_cast<int32_t>(source));
                slots.SetValue(output, isMiss ?
                    pool_.GetValue(poolBase + source) :
                    -1);
            }
            SyncPipes<HardEvent::S_V>();
            SortTopkRow(sources, slots, missCount);
            const uint64_t base = static_cast<uint64_t>(route) * TOPK;
            StoreRange(topkSources_[base], sources, TOPK);
            StoreRange(topkDestinations_[base], slots, TOPK);
            WriteRouteStatus(route, static_cast<int32_t>(missCount));
        }
        WriteRequestStatus(batch, static_cast<int32_t>(budget));
        return true;
    }

    __aicore__ inline void SortTopkRow(
        LocalTensor<int32_t> sources, LocalTensor<int32_t> slots,
        uint32_t missCount)
    {
        LocalTensor<uint32_t> keys = topkBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> payloads = cacheChunkBuf_.Get<uint32_t>();
        LocalTensor<int32_t> resident = residentBuf_.Get<int32_t>();
        LocalTensor<float> scratch = resident[8192U].ReinterpretCast<float>();
        LocalTensor<float> sorted = resident[12288U].ReinterpretCast<float>();
        asc_vf_call<fused_quant_li_manage_hit_sort_vf::PackRow>(
            (__ubuf__ uint32_t *)keys.GetPhyAddr(),
            (__ubuf__ uint32_t *)payloads.GetPhyAddr(),
            (__ubuf__ uint32_t *)sources.GetPhyAddr(),
            (__ubuf__ uint32_t *)slots.GetPhyAddr(),
            missCount, TOPK / 64U);
        PipeBarrier<PIPE_V>();
        Sort<float, true>(sorted, keys.ReinterpretCast<float>(),
            payloads, scratch, TOPK / 32U);
        PipeBarrier<PIPE_V>();
        asc_vf_call<fused_quant_li_manage_hit_sort_vf::Unpack>(
            (__ubuf__ uint32_t *)sources.GetPhyAddr(),
            (__ubuf__ uint32_t *)slots.GetPhyAddr(),
            (__ubuf__ uint32_t *)sorted.GetPhyAddr(), TOPK / 64U);
        PipeBarrier<PIPE_V>();
        SyncPipes<HardEvent::V_MTE3>();
    }

    __aicore__ inline bool CommitFirstFill(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd, uint32_t row,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget,
        LocalTensor<int32_t> topk, LocalTensor<uint32_t> hash)
    {
        const uint64_t poolBase = static_cast<uint64_t>(row) * tiling_->sourceCapacity;
        LocalTensor<int32_t> residentSources = residentBuf_.Get<int32_t>();
        LocalTensor<int32_t> selectedSources = victimBuf_.Get<int32_t>();
        uint32_t resident = 0;
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            LoadTopk(route, topk);
            for (uint32_t index = 0; index < TOPK; ++index) {
                const int32_t token = topk.GetValue(index);
                if (static_cast<uint32_t>(token) < offloadStart || static_cast<uint32_t>(token) >= offloadEnd) {
                    continue;
                }
                uint32_t position = 0;
                bool found = false;
                if (!FindHashPosition(hash, token, position, found) || !found) {
                    return false;
                }
                if ((hash.GetValue(position) >> SLOT_SHIFT) == MISS_SLOT) {
                    // Mark this union source before visiting the next route.
                    // The final slot is assigned after sorting the unique IDs.
                    StoreHashEntry(hash, position,
                        static_cast<uint32_t>(token), resident);
                    selectedSources.SetValue(resident, token);
                    ++resident;
                }
            }
        }
        const uint32_t unionCount = resident;
        // The deduplicated IDs are complete. Hardware sort their chunks and
        // merge them before rebuilding the source->slot hash in sorted order.
        SyncPipes<HardEvent::S_V>();
        SortSelectedSources(unionCount);
        InitHash(hash);
        for (uint32_t index = 0; index < unionCount; ++index) {
            const int32_t token = residentSources.GetValue(index);
            uint32_t position = 0;
            bool found = false;
            if (!FindHashPosition(hash, token, position, found) || found)
                return false;
            StoreHashEntry(hash, position,
                static_cast<uint32_t>(token), index);
        }
        // The selected union is the only set needed by subsequent TopK
        // repair. Do not insert fillers into the 8192-entry union hash.
        if (unionCount > budget)
            return false;
        // The offload interval has enough room for the union and its fillers.
        const uint64_t missBase = static_cast<uint64_t>(batch) * MISS_CAPACITY;

        // Every fallible metadata/union/filler decision is complete.  Only
        // now replace the caller-owned row and publish the C copy pairs.
        // Retire old scalar cache lines before the DMA clear, so a partial
        // SetValue cannot restore stale nonresident entries from those lines.
        SyncFirstFillPoolCache(poolBase);
        ClearFirstFillPool(poolBase);
        StoreRange(missSources_[missBase], residentSources, unionCount);
        for (uint32_t index = 0; index < unionCount; ++index) {
            const int32_t token = residentSources.GetValue(index);
            WritePool(poolBase + static_cast<uint32_t>(token),
                      static_cast<int32_t>(index));
        }
        LocalTensor<int32_t> fillerChunk = cacheChunkBuf_.Get<int32_t>();
        uint32_t fillerCount = 0;
        uint32_t fillerSlot = unionCount;
        for (uint32_t token = offloadStart; token < offloadEnd && fillerSlot < budget; ++token) {
            uint32_t position = 0;
            bool found = false;
            FindHashPosition(hash, static_cast<int32_t>(token), position, found);
            if (found)
                continue;
            WritePool(poolBase + token, static_cast<int32_t>(fillerSlot));
            fillerChunk.SetValue(fillerCount++, static_cast<int32_t>(token));
            ++fillerSlot;
            if (fillerCount == CACHE_CHUNK) {
                StoreRange(missSources_[missBase + fillerSlot - fillerCount],
                           fillerChunk, fillerCount);
                fillerCount = 0;
            }
        }
        if (fillerCount != 0U)
            StoreRange(missSources_[missBase + fillerSlot - fillerCount],
                       fillerChunk, fillerCount);
        // Make all resident stores visible in GM before publishing success.
        SyncFirstFillPoolCache(poolBase);
        PublishFirstFillDestinations(batch, budget);

        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        LocalTensor<int32_t> slots = slotBuf_.Get<int32_t>();
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            LoadTopk(route, topk);
            uint32_t missCount = 0;
            for (uint32_t index = 0; index < TOPK; ++index) {
                const auto source = static_cast<uint32_t>(topk.GetValue(index));
                if (source >= offloadStart && source < offloadEnd) {
                    ++missCount;
                }
            }
            Duplicate(sources, -1, TOPK);
            Duplicate(slots, -1, TOPK);
            SyncPipes<HardEvent::V_S>();
            uint32_t missCursor = 0;
            uint32_t hitCursor = missCount;
            for (uint32_t index = 0; index < TOPK; ++index) {
                const int32_t token = topk.GetValue(index);
                const auto source = static_cast<uint32_t>(token);
                const bool offloaded = source >= offloadStart && source < offloadEnd;
                int32_t slot = -1;
                if (offloaded) {
                    uint32_t position = 0;
                    bool found = false;
                    if (!FindHashPosition(hash, token, position, found) || !found) {
                        return false;
                    }
                    slot = static_cast<int32_t>(hash.GetValue(position) >> SLOT_SHIFT);
                }
                const uint32_t output = offloaded ? missCursor++ : hitCursor++;
                sources.SetValue(output, token);
                slots.SetValue(output, static_cast<int32_t>(slot));
            }
            SyncPipes<HardEvent::S_V>();
            SortTopkRow(sources, slots, missCount);
            const uint64_t base = static_cast<uint64_t>(route) * TOPK;
            StoreRange(topkSources_[base], sources, TOPK);
            StoreRange(topkDestinations_[base], slots, TOPK);
            WriteRouteStatus(route, static_cast<int32_t>(missCount));
        }
        WriteRequestStatus(batch, static_cast<int32_t>(budget));
        return true;
    }

    __aicore__ inline void ProcessRequest(uint32_t batch)
    {
        uint32_t queryStart = 0;
        uint32_t queryEnd = 0;
        if (!QueryRange(batch, queryStart, queryEnd)) {
            MarkError(batch);
            return;
        }
        if (!metadata_.Valid(batch)) {
            MarkError(batch);
            return;
        }
        const int32_t rowValue = entries_.GetValue(batch);
        uint32_t offloadStart = 0U;
        uint32_t offloadEnd = 0U;
        uint32_t finalLength = 0;
        uint32_t budget = 0;
        if (!Validate(batch, queryEnd - queryStart, rowValue,
                      offloadStart, offloadEnd, finalLength, budget)) {
            MarkError(batch);
            return;
        }
        bool ok = false;
        if (queryEnd - queryStart <= FIRST_FILL_INLINE_MAX_ROUTES) {
            // Preserve the established four-route implementation and its UB
            // buffers exactly for the existing workload.
            LocalTensor<int32_t> topk = topkBuf_.Get<int32_t>();
            LocalTensor<uint32_t> hash = hashBuf_.Get<uint32_t>();
            ok = BuildUnion(
                    queryStart, queryEnd, offloadStart, offloadEnd, finalLength,
                    budget, topk, hash) &&
                CommitFirstFill(batch, queryStart, queryEnd,
                    static_cast<uint32_t>(rowValue), offloadStart, offloadEnd,
                    budget, topk, hash);
        } else {
            uint32_t unionCount = 0U;
            ok = BuildWideSelection(batch, queryStart, queryEnd,
                                    offloadStart, offloadEnd, finalLength, budget,
                                    unionCount);
            if (ok)
                ok = CommitWideFirstFill(batch, queryStart, queryEnd,
                                    static_cast<uint32_t>(rowValue),
                                    offloadStart, offloadEnd, budget);
        }
        if (!ok) {
            MarkError(batch);
        }
    }

    TPipe *pipe_ = nullptr;
    const HisparseFusedQuantLightningIndexerManageTilingData *tiling_ = nullptr;
    lim_request_contract::Metadata metadata_;
    GlobalTensor<int32_t> queryEnds_;
    GlobalTensor<int32_t> keyLengths_;
    GlobalTensor<int32_t> offloadLengths_;
    GlobalTensor<int32_t> offloadStarts_;
    GlobalTensor<int32_t> cacheTokens_;
    GlobalTensor<int32_t> states_;
    GlobalTensor<int32_t> entries_;
    GlobalTensor<int32_t> pool_;
    GlobalTensor<int32_t> topkSources_;
    GlobalTensor<int32_t> topkDestinations_;
    GlobalTensor<int32_t> routeMissCounts_;
    GlobalTensor<int32_t> missSources_;
    GlobalTensor<int32_t> missDestinations_;
    GlobalTensor<int32_t> requestMissCounts_;
    bool hasLongSource_ = false;
    GlobalTensor<int32_t> requestStatus_;
    GlobalTensor<int32_t> routeStatus_;
    TBuf<TPosition::VECCALC> topkBuf_;
    TBuf<TPosition::VECCALC> slotBuf_;
    TBuf<TPosition::VECCALC> sourceBuf_;
    TBuf<TPosition::VECCALC> cacheChunkBuf_;
    TBuf<TPosition::VECCALC> hashBuf_;
    TBuf<TPosition::VECCALC> hashTagBuf_;
    TBuf<TPosition::VECCALC> residentBuf_;
    TBuf<TPosition::VECCALC> victimBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;
};
} // namespace
