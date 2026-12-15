#ifndef LIM_OFFLOAD_BITMAP_H
#define LIM_OFFLOAD_BITMAP_H

#include "kernel_operator.h"
#include "lim_payload_layout.h"

namespace lim_offload_bitmap {
using namespace AscendC;

__simd_vf__ inline void MaskMixedResidentSlots(
    __ubuf__ uint16_t *slots, __ubuf__ uint32_t *bitmap, uint32_t validLen,
    uint32_t startInBitmap, uint32_t kvBlockShift)
{
    using namespace AscendC;
    auto all = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<uint32_t> lowBit;
    MicroAPI::RegTensor<uint32_t> wordMask;
    MicroAPI::RegTensor<uint32_t> resident;
    MicroAPI::RegTensor<uint32_t> zero;
    MicroAPI::Duplicate(lowBit, 1U);
    MicroAPI::Duplicate(wordMask, 31U);
    MicroAPI::Duplicate(resident, lim_payload_layout::RESIDENT_SLOT);
    MicroAPI::Duplicate(zero, 0U);
    for (uint32_t offset = 0; offset < validLen; offset += 64U) {
        MicroAPI::RegTensor<int32_t> tokenIndices;
        MicroAPI::Arange(tokenIndices, static_cast<int32_t>(offset));
        auto &tokens = (MicroAPI::RegTensor<uint32_t>&)tokenIndices;
        MicroAPI::MaskReg inRange;
        MicroAPI::Compares<uint32_t, CMPMODE::LT>(inRange, tokens, validLen, all);
        MicroAPI::Arange(tokenIndices, static_cast<int32_t>(offset + startInBitmap));
        MicroAPI::Select(tokens, tokens, zero, inRange);

        MicroAPI::RegTensor<uint32_t> blocks;
        MicroAPI::RegTensor<uint32_t> wordIndices;
        MicroAPI::RegTensor<int32_t> shift;
        MicroAPI::RegTensor<uint32_t> words;
        MicroAPI::ShiftRights(blocks, tokens, static_cast<int16_t>(kvBlockShift), all);
        MicroAPI::ShiftRights(wordIndices, blocks, static_cast<int16_t>(5), all);
        MicroAPI::And((MicroAPI::RegTensor<uint32_t>&)shift, blocks, wordMask, all);
        MicroAPI::Gather(words, bitmap, wordIndices, all);
        MicroAPI::ShiftRight(words, words, shift, all);
        MicroAPI::And(words, words, lowBit, all);

        MicroAPI::MaskReg offloaded;
        MicroAPI::Compare<uint32_t, CMPMODE::EQ>(offloaded, words, lowBit, inRange);
        MicroAPI::RegTensor<uint16_t> packedSlots;
        MicroAPI::LoadAlign<uint16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(packedSlots, slots + offset);
        MicroAPI::RegTensor<uint32_t> classified;
        MicroAPI::Select(classified, (MicroAPI::RegTensor<uint32_t>&)packedSlots, resident, offloaded);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::StoreDist::DIST_PACK_B32>(
            (__ubuf__ uint32_t *)(slots + offset), classified, all);
    }
}

__aicore__ inline void LoadWindow(
    LocalTensor<uint32_t> bitmapLocal, GlobalTensor<uint32_t> bitmap,
    uint32_t firstWord, uint32_t wordCount)
{
    DataCopyPad(bitmapLocal, bitmap[firstWord],
        DataCopyExtParams{1, wordCount * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0},
        DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
}

} // namespace lim_offload_bitmap
#endif
