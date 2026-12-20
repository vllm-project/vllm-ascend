// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_TOPK_VF_H
#define VLLM_HISPARSE_QLIH_QLI_V2_TOPK_VF_H

#include "kernel_operator.h"
#include "qli_v2_contract.h"
#include "qli_v2_sync.h"

namespace qlih {

__simd_vf__ inline void HistogramHigh2048(
    __ubuf__ uint32_t *histogram, __ubuf__ uint16_t *scores, uint16_t loops)
{
    auto all8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<uint16_t> count0;
    AscendC::MicroAPI::RegTensor<uint16_t> count1;
    AscendC::MicroAPI::Duplicate(count0, static_cast<uint16_t>(0));
    AscendC::MicroAPI::Duplicate(count1, static_cast<uint16_t>(0));
    for (uint16_t loop = 0; loop < loops; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> low;
        AscendC::MicroAPI::RegTensor<uint16_t> high;
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B8>(
            low, high, scores + loop * VECTOR_BYTES);
        AscendC::MicroAPI::Histograms<uint8_t, uint16_t,
            AscendC::MicroAPI::HistogramsBinType::BIN0,
            AscendC::MicroAPI::HistogramsType::ACCUMULATE>(
                count0, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(high), all8);
        AscendC::MicroAPI::Histograms<uint8_t, uint16_t,
            AscendC::MicroAPI::HistogramsBinType::BIN1,
            AscendC::MicroAPI::HistogramsType::ACCUMULATE>(
                count1, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(high), all8);
    }
    static constexpr AscendC::MicroAPI::CastTrait even = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait odd = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    AscendC::MicroAPI::RegTensor<uint32_t> even0;
    AscendC::MicroAPI::RegTensor<uint32_t> odd0;
    AscendC::MicroAPI::RegTensor<uint32_t> even1;
    AscendC::MicroAPI::RegTensor<uint32_t> odd1;
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, even>(even0, count0, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, odd>(odd0, count0, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, even>(even1, count1, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, odd>(odd1, count1, all16);
    AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_INTLV_B32>(
        histogram, even0, odd0, all32);
    AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_INTLV_B32>(
        histogram + VECTOR_U16_LANES, even1, odd1, all32);
}

__simd_vf__ inline void FindHighBin2048(
    __ubuf__ uint32_t *highIndices, __ubuf__ uint32_t *nextK,
    __ubuf__ uint32_t *histogram, uint32_t bottomK)
{
    auto all = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    AscendC::MicroAPI::UnalignRegForStore cursor;
    AscendC::MicroAPI::RegTensor<uint32_t> bottom;
    AscendC::MicroAPI::Duplicate(bottom, bottomK);
    for (uint16_t group = 0; group < 4; ++group) {
        AscendC::MicroAPI::RegTensor<int32_t> bins;
        AscendC::MicroAPI::RegTensor<uint32_t> counts;
        AscendC::MicroAPI::Arange(bins, group * VECTOR_U32_LANES);
        AscendC::MicroAPI::LoadAlign<uint32_t>(counts, histogram + group * VECTOR_U32_LANES);
        AscendC::MicroAPI::MaskReg selected;
        AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::GE>(selected, counts, bottom, all);
        AscendC::MicroAPI::RegTensor<uint32_t> compact;
        AscendC::MicroAPI::Squeeze<uint32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(
            compact, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(bins), selected);
        AscendC::MicroAPI::StoreUnAlign<uint32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            highIndices, compact, cursor);
    }
    AscendC::MicroAPI::StoreUnAlignPost(highIndices, cursor);
    AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE,
        AscendC::MicroAPI::MemType::VEC_LOAD>();
    AscendC::MicroAPI::RegTensor<uint32_t> high;
    AscendC::MicroAPI::LoadAlign<uint32_t, AscendC::MicroAPI::LoadDist::DIST_BRC_B8>(
        high, highIndices);
    AscendC::MicroAPI::RegTensor<uint32_t> zero;
    AscendC::MicroAPI::RegTensor<uint8_t> byteOne;
    AscendC::MicroAPI::Duplicate(zero, 0U);
    AscendC::MicroAPI::Duplicate(byteOne, static_cast<uint8_t>(1));
    AscendC::MicroAPI::MaskReg isZero;
    AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::EQ>(isZero, high, zero, all);
    AscendC::MicroAPI::RegTensor<uint32_t> previous;
    AscendC::MicroAPI::Sub(previous, high,
        reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(byteOne), all);
    AscendC::MicroAPI::ShiftRights(previous, previous, static_cast<int16_t>(24), all);
    AscendC::MicroAPI::RegTensor<uint32_t> previousCount;
    AscendC::MicroAPI::Gather(previousCount, histogram, previous, all);
    AscendC::MicroAPI::Select(previousCount, zero, previousCount, isZero);
    AscendC::MicroAPI::RegTensor<uint32_t> remaining;
    AscendC::MicroAPI::Sub(remaining, bottom, previousCount, all);
    AscendC::MicroAPI::StoreAlign<uint32_t>(nextK, remaining, all);
}

__simd_vf__ inline void HistogramLow2048(
    __ubuf__ uint32_t *histogram, __ubuf__ uint16_t *scores,
    __ubuf__ uint32_t *highIndices, uint16_t loops)
{
    auto all8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<uint16_t> count0;
    AscendC::MicroAPI::RegTensor<uint16_t> count1;
    AscendC::MicroAPI::Duplicate(count0, static_cast<uint16_t>(0));
    AscendC::MicroAPI::Duplicate(count1, static_cast<uint16_t>(0));
    AscendC::MicroAPI::RegTensor<uint32_t> target;
    AscendC::MicroAPI::LoadAlign<uint32_t, AscendC::MicroAPI::LoadDist::DIST_BRC_B8>(
        target, highIndices);
    for (uint16_t loop = 0; loop < loops; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> low;
        AscendC::MicroAPI::RegTensor<uint16_t> high;
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B8>(
            low, high, scores + loop * VECTOR_BYTES);
        AscendC::MicroAPI::MaskReg selected;
        AscendC::MicroAPI::Compare<uint8_t, AscendC::CMPMODE::EQ>(selected,
            reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(high),
            reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(target), all8);
        AscendC::MicroAPI::Histograms<uint8_t, uint16_t,
            AscendC::MicroAPI::HistogramsBinType::BIN0,
            AscendC::MicroAPI::HistogramsType::ACCUMULATE>(
                count0, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(low), selected);
        AscendC::MicroAPI::Histograms<uint8_t, uint16_t,
            AscendC::MicroAPI::HistogramsBinType::BIN1,
            AscendC::MicroAPI::HistogramsType::ACCUMULATE>(
                count1, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint8_t> &>(low), selected);
    }
    static constexpr AscendC::MicroAPI::CastTrait even = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait odd = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    AscendC::MicroAPI::RegTensor<uint32_t> even0;
    AscendC::MicroAPI::RegTensor<uint32_t> odd0;
    AscendC::MicroAPI::RegTensor<uint32_t> even1;
    AscendC::MicroAPI::RegTensor<uint32_t> odd1;
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, even>(even0, count0, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, odd>(odd0, count0, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, even>(even1, count1, all16);
    AscendC::MicroAPI::Cast<uint32_t, uint16_t, odd>(odd1, count1, all16);
    AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_INTLV_B32>(
        histogram, even0, odd0, all32);
    AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_INTLV_B32>(
        histogram + VECTOR_U16_LANES, even1, odd1, all32);
}

__simd_vf__ inline void FindKth2048(
    __ubuf__ uint32_t *nextK, __ubuf__ uint32_t *histogram,
    __ubuf__ uint32_t *highIndices, __ubuf__ uint32_t *lowIndices)
{
    auto all32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    AscendC::MicroAPI::UnalignRegForStore cursor;
    AscendC::MicroAPI::RegTensor<uint32_t> bottom;
    AscendC::MicroAPI::LoadAlign<uint32_t>(bottom, nextK);
    for (uint16_t group = 0; group < 4; ++group) {
        AscendC::MicroAPI::RegTensor<int32_t> bins;
        AscendC::MicroAPI::RegTensor<uint32_t> counts;
        AscendC::MicroAPI::Arange(bins, group * VECTOR_U32_LANES);
        AscendC::MicroAPI::LoadAlign<uint32_t>(counts, histogram + group * VECTOR_U32_LANES);
        AscendC::MicroAPI::MaskReg selected;
        AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::GE>(selected, counts, bottom, all32);
        AscendC::MicroAPI::RegTensor<uint32_t> compact;
        AscendC::MicroAPI::Squeeze<uint32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(
            compact, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(bins), selected);
        AscendC::MicroAPI::StoreUnAlign<uint32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            lowIndices, compact, cursor);
    }
    AscendC::MicroAPI::StoreUnAlignPost(lowIndices, cursor);
    AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE,
        AscendC::MicroAPI::MemType::VEC_LOAD>();
    AscendC::MicroAPI::RegTensor<uint32_t> high;
    AscendC::MicroAPI::RegTensor<uint32_t> low;
    AscendC::MicroAPI::LoadAlign<uint32_t, AscendC::MicroAPI::LoadDist::DIST_BRC_B8>(
        high, highIndices);
    AscendC::MicroAPI::LoadAlign<uint32_t, AscendC::MicroAPI::LoadDist::DIST_BRC_B16>(
        low, lowIndices);
    AscendC::MicroAPI::RegTensor<uint16_t> highMask;
    AscendC::MicroAPI::Duplicate(highMask, static_cast<uint16_t>(0xff00U));
    AscendC::MicroAPI::And(high, high,
        reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(highMask), all32);
    AscendC::MicroAPI::RegTensor<uint32_t> kth;
    AscendC::MicroAPI::Add(kth, high, low, all16);
    AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B16>(
        nextK, kth, all32);
}

__simd_vf__ inline void FindIndices2048(
    __ubuf__ uint16_t *output, __ubuf__ uint16_t *scores,
    __ubuf__ uint32_t *nextK, uint16_t loops, bool greater, bool clear)
{
    auto all = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    if (clear) {
        AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    }
    AscendC::MicroAPI::UnalignRegForStore cursor;
    AscendC::MicroAPI::RegTensor<uint32_t> kth;
    AscendC::MicroAPI::LoadAlign<uint32_t, AscendC::MicroAPI::LoadDist::DIST_BRC_B16>(kth, nextK);
    for (uint16_t loop = 0; loop < loops; ++loop) {
        AscendC::MicroAPI::RegTensor<int16_t> indices;
        AscendC::MicroAPI::RegTensor<uint16_t> values;
        AscendC::MicroAPI::Arange(indices, loop * VECTOR_U16_LANES);
        AscendC::MicroAPI::LoadAlign<uint16_t>(values, scores + loop * VECTOR_U16_LANES);
        AscendC::MicroAPI::MaskReg selected;
        if (greater) {
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::GT>(selected, values,
                reinterpret_cast<AscendC::MicroAPI::RegTensor<uint16_t> &>(kth), all);
        } else {
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(selected, values,
                reinterpret_cast<AscendC::MicroAPI::RegTensor<uint16_t> &>(kth), all);
        }
        AscendC::MicroAPI::RegTensor<uint16_t> compact;
        AscendC::MicroAPI::Squeeze<uint16_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(
            compact, reinterpret_cast<AscendC::MicroAPI::RegTensor<uint16_t> &>(indices), selected);
        AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            output, compact, cursor);
    }
    AscendC::MicroAPI::StoreUnAlignPost(output, cursor);
}

__simd_vf__ inline void GatherSelectedScores2048(
    __ubuf__ uint16_t *output, __ubuf__ uint16_t *scores,
    __ubuf__ uint16_t *indices)
{
    auto all = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U16_LANES; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> selected;
        AscendC::MicroAPI::RegTensor<uint16_t> values;
        AscendC::MicroAPI::LoadAlign<uint16_t>(selected, indices + loop * VECTOR_U16_LANES);
        AscendC::MicroAPI::Gather(values, scores, selected, all);
        AscendC::MicroAPI::StoreAlign<uint16_t>(output + loop * VECTOR_U16_LANES, values, all);
    }
}

__simd_vf__ inline void ResolveFirstTokens2048(
    __ubuf__ uint32_t *output, __ubuf__ uint16_t *indices, uint32_t tokenStart)
{
    auto all = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<uint32_t> start;
    AscendC::MicroAPI::Duplicate(start, tokenStart);
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U32_LANES; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> selected;
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            selected, indices + loop * VECTOR_U32_LANES);
        AscendC::MicroAPI::RegTensor<uint32_t> tokens;
        AscendC::MicroAPI::Add(tokens,
            reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(selected), start, all);
        AscendC::MicroAPI::StoreAlign<uint32_t>(output + loop * VECTOR_U32_LANES, tokens, all);
    }
}

__simd_vf__ inline void ResolveCarryTokens2048(
    __ubuf__ uint32_t *output, __ubuf__ uint16_t *indices,
    __ubuf__ uint32_t *history, uint32_t loopBase)
{
    auto all = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<uint32_t> base;
    AscendC::MicroAPI::Duplicate(base, loopBase);
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U32_LANES; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> selected;
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            selected, indices + loop * VECTOR_U32_LANES);
        auto &wide = reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(selected);
        AscendC::MicroAPI::MaskReg current;
        AscendC::MicroAPI::MaskReg previous;
        AscendC::MicroAPI::Compares<uint32_t, AscendC::CMPMODE::GT>(current, wide, TOPK - 1U, all);
        AscendC::MicroAPI::Xor(previous, current, all, all);
        AscendC::MicroAPI::RegTensor<uint32_t> historic;
        AscendC::MicroAPI::RegTensor<uint32_t> currentTokens;
        AscendC::MicroAPI::Gather(historic, history, wide, previous);
        AscendC::MicroAPI::Add(currentTokens, wide, base, current);
        AscendC::MicroAPI::Add(historic, historic, currentTokens, all);
        AscendC::MicroAPI::StoreAlign<uint32_t>(output + loop * VECTOR_U32_LANES, historic, all);
    }
}

__simd_vf__ inline void GatherSelectedPayload2048(
    __ubuf__ uint32_t *output, __ubuf__ uint32_t *payload,
    __ubuf__ uint16_t *indices)
{
    auto all16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    static constexpr AscendC::MicroAPI::CastTrait even = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait odd = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U16_LANES; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> selected;
        AscendC::MicroAPI::LoadAlign<uint16_t>(selected, indices + loop * VECTOR_U16_LANES);
        AscendC::MicroAPI::RegTensor<uint32_t> evenIndices;
        AscendC::MicroAPI::RegTensor<uint32_t> oddIndices;
        AscendC::MicroAPI::Cast<uint32_t, uint16_t, even>(evenIndices, selected, all16);
        AscendC::MicroAPI::Cast<uint32_t, uint16_t, odd>(oddIndices, selected, all16);
        AscendC::MicroAPI::RegTensor<uint32_t> evenPayload;
        AscendC::MicroAPI::RegTensor<uint32_t> oddPayload;
        AscendC::MicroAPI::Gather(evenPayload, payload, evenIndices, all32);
        AscendC::MicroAPI::Gather(oddPayload, payload, oddIndices, all32);
        AscendC::MicroAPI::StoreAlign<uint32_t, AscendC::MicroAPI::StoreDist::DIST_INTLV_B32>(
            output + loop * VECTOR_U16_LANES, evenPayload, oddPayload, all32);
    }
}

__aicore__ inline void SelectTopK2048(
    const AscendC::LocalTensor<uint16_t> &tmpIndices,
    const AscendC::LocalTensor<uint16_t> &selectedScores,
    const AscendC::LocalTensor<uint16_t> &scores,
    const AscendC::LocalTensor<uint32_t> &histogram,
    const AscendC::LocalTensor<uint32_t> &high,
    const AscendC::LocalTensor<uint32_t> &low,
    const AscendC::LocalTensor<uint32_t> &nextK,
    uint32_t validLength, bool writeValues = true)
{
    auto *tmp = (__ubuf__ uint16_t *)tmpIndices.GetPhyAddr();
    auto *output = (__ubuf__ uint16_t *)selectedScores.GetPhyAddr();
    auto *input = (__ubuf__ uint16_t *)scores.GetPhyAddr();
    auto *hist = (__ubuf__ uint32_t *)histogram.GetPhyAddr();
    auto *highBuf = (__ubuf__ uint32_t *)high.GetPhyAddr();
    auto *lowBuf = (__ubuf__ uint32_t *)low.GetPhyAddr();
    auto *rank = (__ubuf__ uint32_t *)nextK.GetPhyAddr();
    const uint16_t histogramLoops = static_cast<uint16_t>(validLength / VECTOR_BYTES);
    const uint16_t inputLoops = static_cast<uint16_t>(validLength / VECTOR_U16_LANES);
    HistogramHigh2048(hist, input, histogramLoops);
    FindHighBin2048(highBuf, rank, hist, validLength - TOPK + 1U);
    HistogramLow2048(hist, input, highBuf, histogramLoops);
    FindKth2048(rank, hist, highBuf, lowBuf);
    FindIndices2048(tmp, input, rank, inputLoops, true, true);
    FindIndices2048(tmp, input, rank, inputLoops, false, false);
    SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
    uint32_t selected = static_cast<uint32_t>(
        AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(uint16_t));
    while (selected < TOPK) {
        const uint32_t cutoff = nextK.GetValue(0) & 0xffffU;
        if (cutoff == 0U) {
            break;
        }
        uint16_t lower = 0U;
        for (uint32_t index = 0; index < validLength; ++index) {
            const uint16_t value = scores.GetValue(index);
            if (value < cutoff && value > lower) {
                lower = value;
            }
        }
        nextK.SetValue(0, lower);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        FindIndices2048(tmp, input, rank, inputLoops, true, true);
        FindIndices2048(tmp, input, rank, inputLoops, false, false);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        selected = static_cast<uint32_t>(
            AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(uint16_t));
    }
    if (writeValues) {
        GatherSelectedScores2048(output, input, tmp);
    }
}

} // namespace qlih

#endif
