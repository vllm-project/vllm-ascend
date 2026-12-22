// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_TOPK_H
#define VLLM_HISPARSE_QLIH_QLI_V2_TOPK_H

#include "kernel_operator.h"
#include "qli_v2_contract.h"
#include "qlih_classify.h"
#include "qli_v2_ub.h"
#include "qli_v2_sync.h"
#include "qli_v2_topk_vf.h"

namespace qlih {

constexpr uint32_t TOPK_CHUNK_ELEMENTS = FILL_TILE_TOKENS;
constexpr uint32_t TOPK_MERGE_SCORE_ELEMENTS = TOPK + TOPK_CHUNK_ELEMENTS;
constexpr uint32_t TOPK_HISTORY_WORDS = 0;
constexpr uint32_t TOPK_HISTOGRAM_WORDS = TOPK;
constexpr uint32_t TOPK_HIGH_WORDS = TOPK_HISTOGRAM_WORDS + VECTOR_BYTES;
constexpr uint32_t TOPK_LOW_WORDS = TOPK_HIGH_WORDS + VECTOR_BYTES;
constexpr uint32_t TOPK_RANK_WORDS = TOPK_LOW_WORDS + VECTOR_BYTES;
constexpr uint32_t TOPK_TMP_WORDS = TOPK_RANK_WORDS + VECTOR_U32_LANES;
constexpr uint32_t TOPK_SCRATCH_WORD_COUNT =
    TOPK_TMP_WORDS + TOPK_MERGE_SCORE_ELEMENTS / 2U;
constexpr uint32_t TOPK_SELECTED_INDEX_CAPACITY = TOPK + VECTOR_U32_LANES;

struct QliV2TopKOffsets {
    uint64_t merged;
    uint64_t prefetched;
    uint64_t indices;
    uint64_t selectedScores;
    uint64_t scratch;
};

__simd_vf__ inline void ResolveFirstSlots2048(
    __ubuf__ uint32_t *output, __ubuf__ uint16_t *indices, uint32_t tokenStart,
    __ubuf__ uint32_t *slots)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> start, miss, invalid;
    Duplicate(start, tokenStart);
    Duplicate(miss, SLOT_MISS);
    Duplicate(invalid, SLOT_INVALID);
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U32_LANES; ++loop) {
        RegTensor<uint16_t> selected;
        LoadAlign<uint16_t, LoadDist::DIST_UNPACK_B16>(selected, indices + loop * VECTOR_U32_LANES);
        auto &relative = reinterpret_cast<RegTensor<uint32_t> &>(selected);
        RegTensor<uint32_t> tokens, slot, tag;
        MaskReg found, missing;
        Gather(slot, slots, relative, all);
        Add(tokens, relative, start, all);
        Compares<uint32_t, AscendC::CMPMODE::LT>(found, slot, PACKED_SLOTS, all);
        Compares<uint32_t, AscendC::CMPMODE::EQ>(missing, slot, static_cast<uint32_t>(EMPTY), all);
        Select(tag, miss, invalid, missing);
        Select(tag, slot, tag, found);
        ShiftLefts(tag, tag, static_cast<int16_t>(SLOT_SHIFT), all);
        Add(tokens, tokens, tag, all);
        StoreAlign<uint32_t>(output + loop * VECTOR_U32_LANES, tokens, all);
    }
}

// Score stores have drained before this point. Mask the causal tail
// only in UB, preserving the GM score representation consumed by FE.
__simd_vf__ inline void ClearScoreTail(__ubuf__ uint16_t *block, uint32_t valid)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> values, zero;
    Duplicate(zero, static_cast<uint16_t>(0), all);
    for (uint16_t i = 0; i < VECTOR_BYTES / VECTOR_U16_LANES; ++i) {
        auto keep = UpdateMask<uint16_t>(valid);
        LoadAlign<uint16_t>(values, block + i * VECTOR_U16_LANES);
        Select(values, values, zero, keep);
        StoreAlign<uint16_t>(block + i * VECTOR_U16_LANES, values, all);
    }
}

class QliV2TopK {
public:
    __aicore__ inline void Init(
        const AscendC::LocalTensor<uint8_t> &arena, const QliV2TopKOffsets &offsets)
    {
        arena_ = arena;
        merged_ = arena[offsets.merged].template ReinterpretCast<uint16_t>();
        prefetched_ = arena[offsets.prefetched].template ReinterpretCast<uint16_t>();
        indices_ = arena[offsets.indices].template ReinterpretCast<int32_t>();
        selectedScores_ = arena[offsets.selectedScores].template ReinterpretCast<uint16_t>();
        scratch_ = arena[offsets.scratch].template ReinterpretCast<uint32_t>();
        history_ = scratch_[TOPK_HISTORY_WORDS];
        histogram_ = scratch_[TOPK_HISTOGRAM_WORDS];
        high_ = scratch_[TOPK_HIGH_WORDS];
        low_ = scratch_[TOPK_LOW_WORDS];
        rank_ = scratch_[TOPK_RANK_WORDS];
        tmpIndices_ = scratch_[TOPK_TMP_WORDS].template ReinterpretCast<uint16_t>();
    }

    HitSink sink;

    // Load the contiguous part of the forward map once per shard, in parallel
    // with score generation. The first score DMA's MTE2_V waits for this copy.
    __aicore__ inline void PrefetchPool(uint32_t begin, uint32_t end)
    {
        AscendC::GlobalTensor<int32_t> pool;
        pool.SetGlobalBuffer(const_cast<__gm__ int *>(sink.pool));
        auto map = arena_[SLOT_MAP].template ReinterpretCast<int32_t>();
        AscendC::DataCopy(map, pool[begin * BLOCK_SIZE], (end - begin) * BLOCK_SIZE);
    }

    __aicore__ inline void ProcessLocalRow(
        const AscendC::LocalTensor<uint16_t> &scores, uint32_t tokenStart, uint32_t length,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores, uint64_t partialOffset)
    {
        const uint32_t aligned = Align256(length);
        if (length != aligned) {
            ClearScoreTail((__ubuf__ uint16_t *)scores[aligned - VECTOR_BYTES].GetPhyAddr(),
                length % VECTOR_BYTES);
            AscendC::PipeBarrier<PIPE_V>();
        }
        SelectTopK2048(tmpIndices_, selectedScores_, scores, histogram_, high_, low_, rank_, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        ResolveFirstTokens2048((__ubuf__ uint32_t *)indices_.GetPhyAddr(),
            (__ubuf__ uint16_t *)tmpIndices_.GetPhyAddr(), tokenStart);
        AscendC::PipeBarrier<PIPE_V>();
        Publish(indices_, selectedScores_, true, partialPayload, partialScores, partialOffset, 0U);
    }

    __aicore__ inline void ProcessRow(
        const AscendC::GlobalTensor<uint16_t> &scores, uint64_t scoreRowOffset,
        uint32_t tokenStart, uint32_t length, uint32_t shardTokens,
        bool split,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores, uint64_t partialOffset, uint64_t outputOffset,
        bool scoreValid = true)
    {
        if (length < TOPK || !scoreValid) {
            FillShortRow(scores, scoreRowOffset, tokenStart, length, split && scoreValid);
            Publish(indices_, selectedScores_, split, partialPayload,
                partialScores, partialOffset, outputOffset);
            return;
        }
        const bool singlePass = shardTokens > TOPK_CHUNK_ELEMENTS &&
            shardTokens <= SINGLE_PASS_TOKENS;
        if (sink.packed) {
            ProcessSinglePass<true>(scores, scoreRowOffset, tokenStart, length,
                split, partialPayload, partialScores, partialOffset, outputOffset);
        } else if (singlePass) {
            ProcessSinglePass<false>(scores, scoreRowOffset, tokenStart, length,
                split, partialPayload, partialScores, partialOffset, outputOffset);
        } else {
            ProcessDoubleBuffer(scores, scoreRowOffset, tokenStart, length, split);
            Publish(indices_, selectedScores_, split, partialPayload,
                partialScores, partialOffset, outputOffset);
        }
    }

private:
    __aicore__ inline uint32_t Align256(uint32_t value) const
    {
        return (value + VECTOR_BYTES - 1U) / VECTOR_BYTES * VECTOR_BYTES;
    }

    __aicore__ inline void LoadScoreBlock(
        const AscendC::LocalTensor<uint16_t> &destination,
        const AscendC::GlobalTensor<uint16_t> &source, uint64_t sourceOffset,
        uint32_t length, uint32_t paddedLength, event_t event)
    {
        // MTE2 writes complete DMA blocks. Let it pad the last block and
        // clear only the remaining histogram lanes, leaving full chunks to DMA.
        constexpr uint32_t dmaElements = ALIGNMENT_BYTES / sizeof(uint16_t);
        const uint32_t dmaLength = (length + dmaElements - 1U) / dmaElements * dmaElements;
        if (paddedLength > dmaLength) {
            AscendC::Duplicate(destination[dmaLength], static_cast<uint16_t>(0), paddedLength - dmaLength);
        }
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        AscendC::DataCopyExtParams copy{
            1U, static_cast<uint32_t>(length * sizeof(uint16_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint16_t> pad{true, 0U, static_cast<uint8_t>(dmaLength - length), 0U};
        AscendC::DataCopyPad(destination, source[sourceOffset], copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event);
    }

    __aicore__ inline void FillShortRow(
        const AscendC::GlobalTensor<uint16_t> &scores, uint64_t scoreRowOffset,
        uint32_t tokenStart, uint32_t length, bool keepScores)
    {
        AscendC::Duplicate(indices_, -1, TOPK + VECTOR_U32_LANES);
        if (keepScores) {
            AscendC::Duplicate(selectedScores_, static_cast<uint16_t>(0), TOPK);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (length != 0U) {
            AscendC::CreateVecIndex(indices_, static_cast<int32_t>(tokenStart), length);
            if (keepScores) {
                SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
                AscendC::DataCopyExtParams copy{
                    1U, static_cast<uint32_t>(length * sizeof(uint16_t)), 0U, 0U, 0U};
                constexpr uint32_t dmaElements = ALIGNMENT_BYTES / sizeof(uint16_t);
                const uint8_t padding = static_cast<uint8_t>((dmaElements - length % dmaElements) % dmaElements);
                AscendC::DataCopyPadExtParams<uint16_t> pad{true, 0U, padding, 0U};
                AscendC::DataCopyPad(selectedScores_, scores[scoreRowOffset + tokenStart], copy, pad);
                SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            }
        }
    }

    template<bool Packed>
    __aicore__ inline void ProcessSinglePass(
        const AscendC::GlobalTensor<uint16_t> &scores, uint64_t scoreRowOffset,
        uint32_t tokenStart, uint32_t length, bool split,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores, uint64_t partialOffset, uint64_t outputOffset)
    {
        using Layout = SinglePassLayout<Packed>;
        auto singleScores = arena_[Layout::SCORES].template ReinterpretCast<uint16_t>();
        auto tmp = arena_[Layout::TMP].template ReinterpretCast<uint16_t>();
        auto histogram = arena_[Layout::HIST].template ReinterpretCast<uint32_t>();
        auto high = arena_[Layout::HIGH].template ReinterpretCast<uint32_t>();
        auto low = arena_[Layout::LOW].template ReinterpretCast<uint32_t>();
        auto rank = arena_[Layout::KTH].template ReinterpretCast<uint32_t>();
        auto values = arena_[Layout::VALUES].template ReinterpretCast<uint16_t>();
        const uint32_t aligned = Align256(length);
        LoadScoreBlock(singleScores, scores, scoreRowOffset + tokenStart,
            length, aligned, EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        SelectTopK2048(tmp, values, singleScores, histogram, high, low, rank, aligned, split);
        AscendC::PipeBarrier<PIPE_V>();
        auto ids = singleScores.template ReinterpretCast<int32_t>();
        if constexpr (Packed) {
            ResolveFirstSlots2048((__ubuf__ uint32_t *)ids.GetPhyAddr(),
                (__ubuf__ uint16_t *)tmp.GetPhyAddr(), tokenStart,
                (__ubuf__ uint32_t *)arena_[SLOT_MAP].GetPhyAddr());
        } else {
            ResolveFirstTokens2048((__ubuf__ uint32_t *)ids.GetPhyAddr(),
                (__ubuf__ uint16_t *)tmp.GetPhyAddr(), tokenStart);
        }
        AscendC::PipeBarrier<PIPE_V>();
        Publish(ids, values, split, partialPayload, partialScores,
            partialOffset, outputOffset);
    }

    __aicore__ inline void ProcessDoubleBuffer(
        const AscendC::GlobalTensor<uint16_t> &scores, uint64_t scoreRowOffset,
        uint32_t tokenStart, uint32_t length, bool split)
    {
        // No previous selection is carried in the first block. Use that
        // space for 2048 more scores to avoid a small final selection.
        const uint32_t firstLength = length < TOPK_MERGE_SCORE_ELEMENTS ? length : TOPK_MERGE_SCORE_ELEMENTS;
        const uint32_t loops = 1U + (length - firstLength + TOPK_CHUNK_ELEMENTS - 1U) / TOPK_CHUNK_ELEMENTS;
        LoadScoreBlock(merged_, scores, scoreRowOffset + tokenStart,
            firstLength, Align256(firstLength), EVENT_ID4);
        for (uint32_t chunk = 0; chunk < loops; ++chunk) {
            auto current = (chunk & 1U) == 0U ? merged_ : prefetched_;
            auto future = (chunk & 1U) == 0U ? prefetched_ : merged_;
            const event_t currentEvent =
                (chunk & 1U) == 0U ? EVENT_ID4 : EVENT_ID5;
            const uint32_t start = chunk ? firstLength + (chunk - 1U) * TOPK_CHUNK_ELEMENTS : 0U;
            const uint32_t remaining = length - start;
            const uint32_t valid = !chunk ? firstLength :
                (remaining < TOPK_CHUNK_ELEMENTS ? remaining : TOPK_CHUNK_ELEMENTS);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(currentEvent);
            if (chunk + 1U < loops) {
                const uint32_t nextStart = start + valid;
                const uint32_t nextRemaining = length - nextStart;
                const uint32_t nextLength =
                    nextRemaining < TOPK_CHUNK_ELEMENTS ? nextRemaining : TOPK_CHUNK_ELEMENTS;
                LoadScoreBlock(future[TOPK], scores,
                    scoreRowOffset + tokenStart + nextStart, nextLength,
                    Align256(nextLength),
                    (chunk & 1U) == 0U ? EVENT_ID5 : EVENT_ID4);
            }
            if (chunk != 0U) {
                AscendC::DataCopy(history_, indices_.template ReinterpretCast<uint32_t>(), TOPK);
                AscendC::DataCopy(current, selectedScores_, TOPK);
                AscendC::PipeBarrier<PIPE_V>();
            }
            const uint32_t validLength = (chunk == 0U ? 0U : TOPK) + Align256(valid);
            SelectTopK2048(tmpIndices_, selectedScores_, current,
                histogram_, high_, low_, rank_, validLength, split || chunk + 1U < loops);
            AscendC::PipeBarrier<PIPE_V>();
            if (chunk == 0U) {
                ResolveFirstTokens2048(
                    (__ubuf__ uint32_t *)indices_.GetPhyAddr(),
                    (__ubuf__ uint16_t *)tmpIndices_.GetPhyAddr(), tokenStart);
            } else {
                ResolveCarryTokens2048(
                    (__ubuf__ uint32_t *)indices_.GetPhyAddr(),
                    (__ubuf__ uint16_t *)tmpIndices_.GetPhyAddr(),
                    (__ubuf__ uint32_t *)history_.GetPhyAddr(),
                    tokenStart + start - TOPK);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Publish(
        const AscendC::LocalTensor<int32_t> &ids,
        const AscendC::LocalTensor<uint16_t> &values, bool split,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores, uint64_t partialOffset, uint64_t outputOffset)
    {
        if (!split) {
            sink.Publish(arena_, ids, outputOffset / TOPK);
            return;
        }
        AscendC::DataCopyExtParams tokenCopy{
            1U, TOPK * sizeof(int32_t), 0U, 0U, 0U};
        AscendC::DataCopyExtParams scoreCopy{
            1U, TOPK * sizeof(uint16_t), 0U, 0U, 0U};
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopyPad(partialPayload[partialOffset],
            ids.template ReinterpretCast<uint32_t>(), tokenCopy);
        AscendC::DataCopyPad(partialScores[partialOffset], values, scoreCopy);
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }

    AscendC::LocalTensor<uint8_t> arena_;
    AscendC::LocalTensor<uint16_t> merged_;
    AscendC::LocalTensor<uint16_t> prefetched_;
    AscendC::LocalTensor<int32_t> indices_;
    AscendC::LocalTensor<uint16_t> selectedScores_;
    AscendC::LocalTensor<uint32_t> scratch_;
    AscendC::LocalTensor<uint32_t> history_;
    AscendC::LocalTensor<uint32_t> histogram_;
    AscendC::LocalTensor<uint32_t> high_;
    AscendC::LocalTensor<uint32_t> low_;
    AscendC::LocalTensor<uint32_t> rank_;
    AscendC::LocalTensor<uint16_t> tmpIndices_;
};

static_assert(TOPK_CHUNK_ELEMENTS == 16384);
static_assert(TOPK_MERGE_SCORE_ELEMENTS == 18432);
static_assert(TOPK_SCRATCH_WORD_COUNT * sizeof(uint32_t) == 48384);

} // namespace qlih

#endif
