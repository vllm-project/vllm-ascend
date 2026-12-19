#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_VF_H
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_VF_H

#include "kernel_operator.h"
#include "lim_request_limits.h"

namespace FusedQuantLiManageUnionVF {
using namespace AscendC;

constexpr uint32_t LANES = 64U;

// Reduce scores across routes in UB, as in the V3 resident scan.
__simd_vf__ inline void MinRankedScores(
    __ubuf__ uint16_t *scores, uint32_t pitch, uint32_t routes, uint32_t length)
{
    auto all = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    for (uint32_t offset = 0U; offset < length; offset += 128U) {
        MicroAPI::RegTensor<uint16_t> best;
        MicroAPI::LoadAlign(best, scores + offset);
        for (uint32_t route = 1U; route < routes; ++route) {
            MicroAPI::RegTensor<uint16_t> value;
            MicroAPI::MaskReg lower;
            MicroAPI::LoadAlign(value, scores + route * pitch + offset);
            MicroAPI::Compare<uint16_t, CMPMODE::LT>(lower, value, best, all);
            MicroAPI::Select(best, value, best, lower);
        }
        MicroAPI::StoreAlign(scores + offset, best, all);
    }
}

__simd_vf__ inline void CompactRankedPoolIndices(
    __ubuf__ uint32_t *indices, __ubuf__ uint32_t *slots, uint32_t length, uint32_t budget)
{
    auto all = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::ClearSpr<SpecialPurposeReg::AR>();
    MicroAPI::UnalignRegForStore cursor;
    for (uint32_t offset = 0U; offset < length; offset += LANES) {
        MicroAPI::RegTensor<int32_t> positions;
        MicroAPI::Arange(positions, static_cast<int32_t>(offset));
        auto &index = (MicroAPI::RegTensor<uint32_t>&)positions;
        MicroAPI::RegTensor<uint32_t> slot;
        MicroAPI::LoadAlign(slot, slots + offset);
        MicroAPI::MaskReg valid;
        MicroAPI::MaskReg occupied;
        MicroAPI::Compares<uint32_t, CMPMODE::LT>(valid, index, length, all);
        MicroAPI::Compares<uint32_t, CMPMODE::LT>(occupied, slot, budget, valid);
        MicroAPI::RegTensor<uint32_t> compact;
        MicroAPI::Squeeze<uint32_t, MicroAPI::GatherMaskMode::STORE_REG>(compact, index, occupied);
        MicroAPI::StoreUnAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(indices, compact, cursor);
    }
    MicroAPI::StoreUnAlignPost(indices, cursor);
}

// MrgSort emits sorted (key, source) pairs. Compare each source with its
// global predecessor, including at vector boundaries, then compact once.
// Invalid lanes gather pair zero, never beyond the last valid input pair.
// No packed GatherMask predicate/repeat geometry or scalar O(total) walk.
__simd_vf__ void DeduplicateSortedPairs(
    __ubuf__ uint32_t *dst, __ubuf__ uint32_t *pairs, uint32_t total)
{
    MicroAPI::MaskReg all =
        MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<uint32_t> zero;
    MicroAPI::RegTensor<uint32_t> one;
    MicroAPI::RegTensor<uint32_t> limit;
    MicroAPI::RegTensor<uint32_t> sentinel;
    MicroAPI::Duplicate(zero, 0U);
    MicroAPI::Duplicate(one, 1U);
    MicroAPI::Duplicate(limit, total);
    MicroAPI::Duplicate(sentinel, 0xffffffffU); // outside the 17-bit source domain
    MicroAPI::ClearSpr<SpecialPurposeReg::AR>();
    MicroAPI::UnalignRegForStore alignOut;

    for (uint32_t base = 0U; base < total; base += LANES) {
        MicroAPI::RegTensor<int32_t> positions;
        MicroAPI::Arange(positions, static_cast<int32_t>(base));
        auto &position = (MicroAPI::RegTensor<uint32_t>&)positions;
        MicroAPI::MaskReg valid;
        MicroAPI::MaskReg first;
        MicroAPI::MaskReg hasPrevious;
        MicroAPI::Compare<uint32_t, CMPMODE::LT>(valid, position, limit, all);
        MicroAPI::Compare<uint32_t, CMPMODE::EQ>(first, position, zero, all);
        MicroAPI::Compare<uint32_t, CMPMODE::GT>(hasPrevious, position, zero, all);
        MicroAPI::And(hasPrevious, hasPrevious, valid, all);

        MicroAPI::RegTensor<uint32_t> currentOffset;
        MicroAPI::RegTensor<uint32_t> previousOffset;
        MicroAPI::Select(currentOffset, position, zero, valid);
        MicroAPI::Sub(previousOffset, position, one, all);
        MicroAPI::Select(previousOffset, previousOffset, zero, hasPrevious);
        MicroAPI::ShiftLefts(currentOffset, currentOffset, static_cast<int16_t>(1), all);
        MicroAPI::ShiftLefts(previousOffset, previousOffset, static_cast<int16_t>(1), all);
        MicroAPI::Add(currentOffset, currentOffset, one, all);
        MicroAPI::Add(previousOffset, previousOffset, one, all);

        MicroAPI::RegTensor<uint32_t> current;
        MicroAPI::RegTensor<uint32_t> previous;
        MicroAPI::Gather(current, pairs, currentOffset, all);
        MicroAPI::Gather(previous, pairs, previousOffset, all);
        MicroAPI::Select(previous, sentinel, previous, first);
        MicroAPI::MaskReg keep;
        MicroAPI::Compare<uint32_t, CMPMODE::NE>(keep, current, previous, all);
        MicroAPI::And(keep, keep, valid, all);
        MicroAPI::RegTensor<uint32_t> compact;
        MicroAPI::Squeeze<uint32_t, MicroAPI::GatherMaskMode::STORE_REG>(
            compact, current, keep);
        MicroAPI::StoreUnAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            dst, compact, alignOut);
    }
    MicroAPI::StoreUnAlignPost(dst, alignOut);
}

} // namespace FusedQuantLiManageUnionVF

#endif
