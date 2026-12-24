// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_SCORE_VECTOR_H
#define VLLM_HISPARSE_QLIH_QLI_V2_SCORE_VECTOR_H

#include "kernel_operator.h"
#include "qli_v2_contract.h"
#include "qli_v2_ub.h"
#include "qli_v2_sync.h"
#include "qli_v2_score_vf.h"
#include "qli_v2_topk.h"

namespace qlih {

struct QliV2ScoreVectorLayout {
    uint64_t resultBytes;
    uint64_t weightSource;
    uint64_t weight;
    uint64_t keyScale;
    uint64_t queryScale;
    uint64_t output;
    QliV2TopKOffsets topk;
    uint64_t end;
};

__aicore__ inline uint64_t AlignScoreUbOffset(uint64_t offset)
{
    return (offset + ALIGNMENT_BYTES - 1U) / ALIGNMENT_BYTES * ALIGNMENT_BYTES;
}

__aicore__ inline bool BuildScoreVectorLayout(
    uint32_t heads, uint32_t queryTile, QliV2ScoreVectorLayout &layout)
{
    if (heads == 0U || heads > VECTOR_U16_LANES || queryTile == 0U ||
        queryTile > REQUEST_ROUTE_LIMIT || (queryTile & 1U) != 0U) {
        return false;
    }
    const uint64_t routes = (queryTile + 1U) / 2U;
    const uint64_t mBase = heads * queryTile;
    layout = QliV2ScoreVectorLayout{};
    layout.resultBytes = mBase * 2U * VECTOR_U32_LANES * sizeof(float);
    uint64_t cursor = layout.resultBytes;
    layout.weightSource = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_BYTES * sizeof(bfloat16_t));
    layout.weight = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_U16_LANES * sizeof(float));
    layout.keyScale = cursor;
    cursor = AlignScoreUbOffset(cursor + 2U * TOPK * sizeof(float));
    layout.queryScale = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_U16_LANES * sizeof(float));
    layout.output = cursor;
    cursor = AlignScoreUbOffset(cursor + 2U * routes * VECTOR_U16_LANES * sizeof(uint16_t));
    // The two score groups borrow the front of the idle TopK buffer.
    // SelectRows waits for MTE3 before either TopK layout can reuse it.
    static_assert(2U * 2U * SCORE_STORE_ROW_ELEMENTS <= TOPK_MERGE_SCORE_ELEMENTS);
    // Even the entire merge buffer ends below the prefetched map.
    static_assert(UB_BYTES - (TOPK_SCRATCH_WORD_COUNT * sizeof(uint32_t) +
                  TOPK_MERGE_SCORE_ELEMENTS * sizeof(uint16_t)) <= SLOT_MAP);
    layout.topk.merged = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_MERGE_SCORE_ELEMENTS * sizeof(uint16_t));
    layout.topk.indices = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SELECTED_INDEX_CAPACITY * sizeof(int32_t));
    layout.topk.selectedScores = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SELECTED_INDEX_CAPACITY * sizeof(uint16_t));
    layout.topk.scratch = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SCRATCH_WORD_COUNT * sizeof(uint32_t));
    layout.topk.prefetched = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_MERGE_SCORE_ELEMENTS * sizeof(uint16_t));
    layout.end = cursor;
    return layout.end <= UB_BYTES && layout.resultBytes <= SINGLE_PASS_UB_START;
}

class QliV2ScoreVector {
public:
    __aicore__ inline bool Init(
        const AscendC::LocalTensor<uint8_t> &arena,
        const QliV2ScoreVectorLayout &layout, uint32_t heads, uint32_t queryTile,
        uint32_t aivId, uint32_t weightStride, uint32_t scaleStride,
        uint32_t blockTableWidth, uint32_t scoreRowPitch,
        const AscendC::GlobalTensor<bfloat16_t> &weights,
        const AscendC::GlobalTensor<float> &queryScale,
        const AscendC::GlobalTensor<float> &keyScale,
        const AscendC::GlobalTensor<int32_t> &blockTable,
        const AscendC::GlobalTensor<uint16_t> &scores)
    {
        if (layout.end > UB_BYTES) {
            return false;
        }
        heads_ = heads;
        queryTile_ = queryTile;
        mBase_ = heads * queryTile;
        aivId_ = aivId;
        parity_ = aivId & 1U;
        weightStride_ = weightStride;
        scaleStride_ = scaleStride;
        blockTableWidth_ = blockTableWidth;
        scoreRowPitch_ = scoreRowPitch;
        weightsGm_ = weights;
        queryScaleGm_ = queryScale;
        keyScaleGm_ = keyScale;
        blockTableGm_ = blockTable;
        scoreGm_ = scores;
        result_ = arena.ReinterpretCast<float>();
        weightSource_ = arena[layout.weightSource].template ReinterpretCast<bfloat16_t>();
        weight_ = arena[layout.weight].template ReinterpretCast<float>();
        keyScale_ = arena[layout.keyScale].template ReinterpretCast<float>();
        queryScale_ = arena[layout.queryScale].template ReinterpretCast<float>();
        output_ = arena[layout.output].template ReinterpretCast<uint16_t>();
        // Reuse the idle merge and prefetch regions as two independent
        // score rows. Neither overlaps indices, selected scores or scratch.
        localPitch_ = (layout.topk.prefetched - layout.output) / sizeof(uint16_t);
        topk_.Init(arena, layout.topk);
        return true;
    }

    __aicore__ inline HitSink &Sink() { return topk_.sink; }

    __aicore__ inline void AllocEvents()
    {
        scaleReady_ = static_cast<event_t>(
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
        AivSetFlag(0U);
        AivSetFlag(1U);
        using namespace AscendC;
        auto *pipe = GetTPipePtr();
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            scoreReady_[slot] = static_cast<event_t>(
                pipe->AllocEventID<AscendC::HardEvent::V_MTE3>());
            scoreFree_[slot] = static_cast<event_t>(
                pipe->AllocEventID<AscendC::HardEvent::MTE3_V>());
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
        }
    }

    __aicore__ inline void FreeEvents()
    {
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
        }
        GlobalWritePipeBarrier();
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(scaleReady_);
        using namespace AscendC;
        auto *pipe = GetTPipePtr();
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(scoreReady_[slot]);
        }
    }

    __aicore__ inline void BeginGroup(
        uint32_t batch, uint32_t queryBegin, uint32_t group,
        uint32_t active, uint32_t splitPages, uint64_t scoreBase)
    {
        batch_ = batch;
        queryBegin_ = queryBegin;
        group_ = group;
        active_ = active;
        scoreBase_ = scoreBase;
        // Only split rows publish partial TopK. Unsplit HitSink::Publish
        // also borrows the second score region as classification workspace.
        // The local second row and the packed forward map share UB.
        local_ = !topk_.sink.packed && splitPages != 0 &&
                 splitPages <= TOPK_MERGE_SCORE_ELEMENTS / BLOCK_SIZE;
        ubPitch_ = local_ ? localPitch_ : SCORE_STORE_ROW_ELEMENTS;
        const uint32_t firstCount = (active + 1U) / 2U;
        firstRow_ = parity_ * firstCount;
        ownedRows_ = parity_ == 0U ? firstCount : active / 2U;
    }

    __aicore__ inline void ComputeWeighted(
        uint32_t s2, uint32_t beginS2, uint32_t endS2, uint32_t scanLength, uint32_t resultSlot)
    {
        if (ownedRows_ == 0U) {
            AivWaitFlag(2U + resultSlot);
            AivSetFlag(resultSlot);
            return;
        }
        // Begin the first scale window at this shard's first logical page.
        static_assert(TOPK == CUBE_TILE_ROWS * BLOCK_SIZE);
        const uint32_t relative = s2 - beginS2;
        const uint32_t scaleSlot = (relative / CUBE_TILE_ROWS) & 1U;
        if (relative % CUBE_TILE_ROWS == 0U) {
            const uint32_t shardEnd = endS2 * BLOCK_SIZE;
            const uint32_t limit = scanLength < shardEnd ? scanLength : shardEnd;
            if (relative == 0U) {
                LoadWeights();
                LoadKeyScale(s2, limit, 0U);
                if (topk_.sink.packed) topk_.PrefetchPool(beginS2, endS2);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
            const uint32_t next = s2 + CUBE_TILE_ROWS;
            if (next < endS2) LoadKeyScale(next, limit, scaleSlot ^ 1U);
        }
        const uint32_t scaleOffset = scaleSlot * TOPK + relative % CUBE_TILE_ROWS * BLOCK_SIZE;
        const uint32_t group = (relative / SCORE_STORE_PAGES) & 1U;
        const uint32_t page = relative % SCORE_STORE_PAGES;
        const uint32_t base = local_ ? (relative - page) * VECTOR_U16_LANES
                                     : group * 2U * SCORE_STORE_ROW_ELEMENTS;
        auto output = (__ubuf__ uint16_t *)output_[base + page * VECTOR_U16_LANES].GetPhyAddr();
        auto qk = (__ubuf__ float *)result_[resultSlot * VECTOR_U32_LANES].GetPhyAddr();
        auto weights = (__ubuf__ float *)weight_.GetPhyAddr();
        auto scales = (__ubuf__ float *)keyScale_[scaleOffset].GetPhyAddr();
        AivWaitFlag(2U + resultSlot);
        if (page == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
        }
        if (ownedRows_ == 2U) {
            WeightedScoreSequentialHeads<true>(output, qk, mBase_ * VECTOR_U32_LANES,
                weights, heads_, scales, ubPitch_);
        } else {
            WeightedScoreSequentialHeads<false>(output, qk, mBase_ * VECTOR_U32_LANES,
                weights, heads_, scales, ubPitch_);
        }
        // FIX may reuse the QK bank as soon as V consumes it. The score
        // output ring is independent and MTE3 only reads that ring.
        AivSetFlag(resultSlot);
        const uint32_t pages = page + 1U;
        if (pages != SCORE_STORE_PAGES && s2 + 1U != endS2) return;

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        static_assert(BLOCK_SIZE == VECTOR_U16_LANES);
        constexpr uint32_t pageBytes = BLOCK_SIZE * sizeof(uint16_t);
        static_assert(pageBytes % ALIGNMENT_BYTES == 0U);
        const uint32_t copyBytes = pages * pageBytes;
        // UB gaps count 32-byte blocks, GM gaps count bytes. The final
        // transfer writes exactly the pages owned by this shard.
        const uint32_t ubGap = (ubPitch_ - pages * BLOCK_SIZE) / (ALIGNMENT_BYTES / sizeof(uint16_t));
        const uint32_t gmGap = scoreRowPitch_ * sizeof(uint16_t) - copyBytes;
        const AscendC::DataCopyExtParams copy{
            static_cast<uint16_t>(ownedRows_), copyBytes, ubGap, gmGap, 0U};
        AscendC::DataCopyPad(
            scoreGm_[scoreBase_ + firstRow_ * scoreRowPitch_ + (s2 - page) * BLOCK_SIZE],
            output_[base], copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
    }

    __aicore__ inline void SelectRows(
        uint32_t routes, uint32_t beginS2, uint32_t endS2, uint32_t scanLength,
        bool split, uint32_t partialSlot,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores)
    {
        if (ownedRows_ == 0U) {
            return;
        }
        // TopK orders its MTE2 score reads after V, so fence the score stores on V.
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
        const uint32_t tokenStart = beginS2 * BLOCK_SIZE;
        const uint32_t shardTokens = (endS2 - beginS2) * BLOCK_SIZE;
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t scoreRow = firstRow_ + row;
            uint32_t end = scanLength - routes + group_ * queryTile_ + scoreRow + 1U;
            const uint32_t shardEnd = endS2 * BLOCK_SIZE;
            if (end > shardEnd) {
                end = shardEnd;
            }
            const uint32_t length = end > tokenStart ? end - tokenStart : 0U;
            const uint32_t route = group_ * queryTile_ + scoreRow;
            const uint64_t output = static_cast<uint64_t>(queryBegin_ + route) * TOPK;
            const uint64_t partial =
                (static_cast<uint64_t>(partialSlot) * queryTile_ + scoreRow) * TOPK;
            if (local_ && length >= TOPK) {
                topk_.ProcessLocalRow(output_[row * ubPitch_], tokenStart, length,
                    partialPayload, partialScores, partial);
                continue;
            }
            topk_.ProcessRow(scoreGm_, scoreBase_ + scoreRow * scoreRowPitch_,
                tokenStart, length, shardTokens, split,
                partialPayload, partialScores, partial, output);
        }
    }

    __aicore__ inline void PublishShortRows(
        uint32_t routes, uint32_t scanLength,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores)
    {
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t scoreRow = firstRow_ + row;
            const uint32_t route = group_ * queryTile_ + scoreRow;
            const uint32_t visible = scanLength - routes + route + 1U;
            topk_.ProcessRow(scoreGm_, scoreBase_ + scoreRow * scoreRowPitch_,
                0U, visible, visible, false, partialPayload, partialScores,
                0U, static_cast<uint64_t>(queryBegin_ + route) * TOPK,
                false);
        }
    }

private:
    static constexpr uint32_t SCORE_OUTPUT_SLOTS = 2U;

    __aicore__ inline void LoadWeights()
    {
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t route = group_ * queryTile_ + firstRow_ + row;
            AscendC::DataCopyExtParams weightCopy{
                1U, static_cast<uint32_t>(heads_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<bfloat16_t> weightPad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(weightSource_[row * VECTOR_BYTES],
                weightsGm_[static_cast<uint64_t>(queryBegin_ + route) * weightStride_],
                weightCopy, weightPad);
            AscendC::DataCopyExtParams scaleCopy{
                1U, static_cast<uint32_t>(heads_ * sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<float> scalePad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(queryScale_[row * VECTOR_U16_LANES],
                queryScaleGm_[static_cast<uint64_t>(queryBegin_ + route) * heads_],
                scaleCopy, scalePad);
        }
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            auto weight = weight_[row * VECTOR_U16_LANES];
            AscendC::Cast(weight, weightSource_[row * VECTOR_BYTES], AscendC::RoundMode::CAST_NONE, heads_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            auto weight = weight_[row * VECTOR_U16_LANES];
            AscendC::Mul(weight, weight, queryScale_[row * VECTOR_U16_LANES], heads_);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadKeyScale(uint32_t scaleGroup, uint32_t scanLength, uint32_t slot)
    {
        uint32_t length = scanLength - scaleGroup * BLOCK_SIZE;
        if (length > TOPK) {
            length = TOPK;
        }
        auto destination = keyScale_[slot * TOPK];
        const uint32_t tail = length % BLOCK_SIZE;
        if (tail != 0U) {
            AscendC::Duplicate(destination[length - tail], 0.0F, BLOCK_SIZE);
        }
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        // Physical pages may be scattered. Reuse the DMA descriptor for
        // full pages and compute padding only for the final partial page.
        const uint32_t full = length / BLOCK_SIZE;
        const uint32_t base = batch_ * blockTableWidth_ + scaleGroup;
        AscendC::DataCopyExtParams copy{1U, BLOCK_SIZE * sizeof(float), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        // Keep a constant trip count for the unrolled path. A short window
        // must stop at its last valid page even when the shard ends mid-tile.
        if (full == CUBE_TILE_ROWS) {
#pragma unroll 4
            for (uint32_t page = 0; page < CUBE_TILE_ROWS; ++page) {
                const int32_t physical = blockTableGm_.GetValue(base + page);
                AscendC::DataCopyPad(destination[page * BLOCK_SIZE],
                    keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, pad);
            }
        } else {
            for (uint32_t page = 0; page < full; ++page) {
                const int32_t physical = blockTableGm_.GetValue(base + page);
                AscendC::DataCopyPad(destination[page * BLOCK_SIZE],
                    keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, pad);
            }
        }
        if (tail != 0U) {
            const int32_t physical = blockTableGm_.GetValue(base + full);
            copy.blockLen = tail * sizeof(float);
            constexpr uint32_t dmaElements = ALIGNMENT_BYTES / sizeof(float);
            AscendC::DataCopyPadExtParams<float> endPad{
                true, 0U, static_cast<uint8_t>((dmaElements - tail % dmaElements) % dmaElements), 0.0F};
            AscendC::DataCopyPad(destination[full * BLOCK_SIZE],
                keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, endPad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
    }

    event_t scaleReady_{};
    AscendC::GlobalTensor<bfloat16_t> weightsGm_;
    AscendC::GlobalTensor<float> queryScaleGm_;
    AscendC::GlobalTensor<float> keyScaleGm_;
    AscendC::GlobalTensor<int32_t> blockTableGm_;
    AscendC::GlobalTensor<uint16_t> scoreGm_;
    AscendC::LocalTensor<float> result_;
    AscendC::LocalTensor<bfloat16_t> weightSource_;
    AscendC::LocalTensor<float> weight_;
    AscendC::LocalTensor<float> keyScale_;
    AscendC::LocalTensor<float> queryScale_;
    AscendC::LocalTensor<uint16_t> output_;
    QliV2TopK topk_;
    event_t scoreReady_[SCORE_OUTPUT_SLOTS]{};
    event_t scoreFree_[SCORE_OUTPUT_SLOTS]{};
    uint32_t heads_ = 0U;
    uint32_t queryTile_ = 0U;
    uint32_t mBase_ = 0U;
    uint32_t aivId_ = 0U;
    uint32_t parity_ = 0U;
    uint32_t weightStride_ = 0U;
    uint32_t scaleStride_ = 0U;
    uint32_t blockTableWidth_ = 0U;
    uint32_t scoreRowPitch_ = 0U;
    uint32_t batch_ = 0U;
    uint32_t queryBegin_ = 0U;
    uint32_t group_ = 0U;
    uint32_t active_ = 0U;
    uint32_t firstRow_ = 0U;
    uint32_t ownedRows_ = 0U;
    bool local_ = false;
    uint32_t localPitch_ = 0U;
    uint32_t ubPitch_ = 0U;
    uint64_t scoreBase_ = 0U;
};

} // namespace qlih

#endif
