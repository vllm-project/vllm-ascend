// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "qsfa_a5_bsnd_service_cube.h"

namespace qsfa_a5_bsnd {
namespace R = AscendC::MicroAPI;
constexpr float Excluded = -__builtin_inff();
constexpr R::CastTrait BfRound{R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr R::CastTrait ExpandFp8{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};

constexpr R::CastTrait ExpandFp8Odd{R::RegLayout::ONE, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                    RoundMode::UNKNOWN};
constexpr R::CastTrait BfRoundOdd{R::RegLayout::ONE, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING,
                                  RoundMode::CAST_RINT};

// Convert logical IDs to bounded record numbers. Keep their original lane order,
// including duplicates. The last occupied tile may follow arbitrary empty tiles.
template <bool Trim, int Width = TopK>
__simd_vf__ inline void ResolveIds(__ubuf__ uint32_t *ids, __ubuf__ float *bias, __ubuf__ int32_t *count,
                                   uint32_t visible, uint32_t localRows) {
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> id, safe, invalid, zero, latest, block, selected;
    R::RegTensor<float> minusInf, noBias, w;
    R::MaskReg live;
    R::Duplicate(invalid, ~0U);
    R::Duplicate(zero, 0U);
    R::Duplicate(latest, 0U);
    R::Duplicate(noBias, 0.F);
    R::Duplicate(minusInf, Excluded);
    for (uint16_t c = 0; c < Width / 64; ++c) {
        R::LoadAlign(id, ids + c * 64);
        const uint32_t limit = Width > TopK && c < KTile / 64 ? localRows : visible;
        R::CompareScalar<uint32_t, CMPMODE::LT>(live, id, limit, all);
        R::Select(safe, id, invalid, live);
        R::Select(w, noBias, minusInf, live);
        R::StoreAlign(ids + c * 64, safe, all);
        R::StoreAlign(bias + c * 64, w, all);
        if constexpr (Trim) {
            R::Duplicate(block, static_cast<uint32_t>(c / 2 + 1));
            R::Select(selected, block, zero, live);
            R::Max(latest, latest, selected, all);
        }
    }
    if constexpr (Trim) {
        R::Reduce<R::ReduceType::MAX, uint32_t, uint32_t, R::MaskMergeMode::ZEROING>(selected, latest, all);
        R::StoreAlign<uint32_t, R::StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ uint32_t *)count, selected, all);
    }
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
}

template <bool Trim, int Width, bool MultiUnit = false>
__simd_vf__ inline void ResolvePagedIds(__ubuf__ uint32_t *ids, __ubuf__ float *bias, __ubuf__ int32_t *count,
                                   uint32_t visible, __ubuf__ uint32_t *table, uint32_t pageCount,
                                   uint32_t pageSize, uint32_t pageMultiplier, uint32_t indexWidth) {
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> id, safe, invalid, zero, latest, block, selected;
    R::RegTensor<float> minusInf, noBias, w;
    R::MaskReg live;
    R::Duplicate(invalid, ~0U);
    R::Duplicate(zero, 0U);
    R::Duplicate(latest, 0U);
    R::Duplicate(noBias, 0.F);
    R::Duplicate(minusInf, Excluded);
    R::RegTensor<uint32_t> multiplier;
    if constexpr (MultiUnit) {
        R::Duplicate(multiplier, pageMultiplier);
    }
    constexpr int slots = (Width + KTile - 1) / KTile * KTile;
    uint32_t remaining = indexWidth;
    for (uint16_t c = 0; c < slots / 64; ++c) {
        // The unsigned bounds check below also rejects negative int32 IDs.
        R::LoadAlign(id, ids + c * 64);
        {
            // Mask all padding behind the actual index row before page lookup.
            auto present = R::UpdateMask<uint32_t>(remaining);
            R::Select(id, id, invalid, present);
            R::RegTensor<uint32_t> logical, physical, offset, base;
            R::CompareScalar<uint32_t, CMPMODE::LT>(live, id, visible, all);
            R::Select(id, id, zero, live);
            if constexpr (MultiUnit) {
                // For n = pageSize / 64, divide u = id >> 6 by n via mulhi(u, ceil(2^32 / n)).
                // u < 16384*n <= 2^20, so rounding adds < 2^-12, less than the 1/n gap to the next integer.
                R::RegTensor<uint32_t> units, low;
                R::ShiftRights(units, id, static_cast<int16_t>(6), all);
                R::Mull(low, logical, units, multiplier, all);
            } else {
                R::ShiftRights(logical, id, static_cast<int16_t>(6), all);
            }
            R::Gather(physical, table, logical, all);
            R::Select(physical, physical, invalid, live);
            R::CompareScalar<uint32_t, CMPMODE::LT>(live, physical, pageCount, all);
            R::Muls(base, logical, MultiUnit ? pageSize : 64U, all);
            R::Sub(offset, id, base, all);
            R::Muls(base, physical, MultiUnit ? pageSize : 64U, all);
            R::Add(id, base, offset, all);
        }
        R::Select(safe, id, invalid, live);
        R::Select(w, noBias, minusInf, live);
        R::StoreAlign(ids + c * 64, safe, all);
        R::StoreAlign(bias + c * 64, w, all);
        if constexpr (Trim) {
            R::Duplicate(block, static_cast<uint32_t>(c / 2 + 1));
            R::Select(selected, block, zero, live);
            R::Max(latest, latest, selected, all);
        }
    }
    if constexpr (Trim) {
        R::Reduce<R::ReduceType::MAX, uint32_t, uint32_t, R::MaskMergeMode::ZEROING>(selected, latest, all);
        R::StoreAlign<uint32_t, R::StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ uint32_t *)count, selected, all);
    }
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
}

// 16 records, NZ block pitch 17. Zero excluded lanes before the Cube sees K/V,
// including the case where the gathered dummy record contains a NaN.
__simd_vf__ inline void PackRecords(__ubuf__ uint8_t *raw, __ubuf__ BF *dst, __ubuf__ float *bias) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    auto bytes = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
    auto ropeMask = R::CreateMask<BF, R::MaskPattern::VL64>();
    R::RegTensor<float> scale, x, y;
    R::RegTensor<BF> a, b, packed, rope, zero;
    R::Duplicate<uint16_t>((R::RegTensor<uint16_t> &)zero, static_cast<uint16_t>(0));
    for (uint16_t row = 0; row < 16; ++row) {
        auto rec = raw + row * RawPitch;

        R::MaskReg live32;
        R::RegTensor<uint32_t> tag;
        R::LoadAlign<uint32_t, R::LoadDist::DIST_BRC_B32>(tag, (__ubuf__ uint32_t *)(bias + row));
        R::CompareScalar<uint32_t, CMPMODE::EQ>(live32, tag, 0U, all);
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(scale, (__ubuf__ float *)(rec + 640) + group);
            // One 16-bit load supplies two FP8 lanes per 32-bit slot. A byte mask
            // enables both source positions, including the odd byte selected by ONE.
            R::RegTensor<uint16_t> pair;
            R::LoadAlign<uint16_t, R::LoadDist::DIST_UNPACK_B16>(pair, (__ubuf__ uint16_t *)(rec + group * 128));
            R::Cast<float, fp8_e4m3fn_t, ExpandFp8>(x, (R::RegTensor<fp8_e4m3fn_t> &)pair, bytes);
            R::Cast<float, fp8_e4m3fn_t, ExpandFp8Odd>(y, (R::RegTensor<fp8_e4m3fn_t> &)pair, bytes);
            R::Mul(x, x, scale, all);
            R::Mul(y, y, scale, all);
            R::Cast<BF, float, BfRound>(a, x, live32);
            R::Cast<BF, float, BfRoundOdd>(b, y, live32);
            R::Or((R::RegTensor<uint16_t> &)packed, (R::RegTensor<uint16_t> &)a, (R::RegTensor<uint16_t> &)b, b16);
            auto out = dst + group * 128 * 17 + row * 16;
            R::StoreAlign<BF, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(out, packed, 17, 1,
                                                                                                  b16);
        }
        R::LoadAlign(rope, (__ubuf__ BF *)(rec + 512));
        R::Select<uint32_t>((R::RegTensor<uint32_t> &)rope, (R::RegTensor<uint32_t> &)rope,
                            (R::RegTensor<uint32_t> &)zero, live32);

        auto out = dst + 512 * 17 + row * 16;
        R::StoreAlign<BF, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(out, rope, 17, 1,
                                                                                              ropeMask);
    }
}

// Statistics use two alternating banks with capacity for 16 heads per AIV.
template <bool First>
__simd_vf__ inline void Softmax(__ubuf__ float *scores, __ubuf__ float *bias, __ubuf__ BF *prob, __ubuf__ float *old,
                                __ubuf__ float *next, float scale, __ubuf__ float *sinks, uint16_t liveHeads) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    R::RegTensor<float> w0, w1, x, y, prevMax, prevSum, peak, peak0, decay, den, den0;
    R::RegTensor<BF> a, b, packed, other;
    R::LoadAlign(w0, bias);
    R::LoadAlign(w1, bias + 64);
    for (uint16_t h = 0; h < liveHeads; ++h) {
        if constexpr (First) {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(prevMax, sinks + h);
            R::Duplicate(prevSum, 1.F);
        } else {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(prevMax, old + h);
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(prevSum, old + 16 + h);
        }
        R::LoadAlign(x, scores + h * 128);
        R::LoadAlign(y, scores + h * 128 + 64);
        R::Muls(x, x, scale, all);
        R::Muls(y, y, scale, all);
        R::Add(x, x, w0, all);
        R::Add(y, y, w1, all);
        R::Max(peak, x, y, all);
        R::Reduce<R::ReduceType::MAX, float, float, R::MaskMergeMode::ZEROING>(peak0, peak, all);
        R::Duplicate<float, R::HighLowPart::LOWEST, R::MaskMergeMode::ZEROING>(peak, peak0, all);
        R::Max(peak, peak, prevMax, all);
        R::Sub(decay, prevMax, peak, all);
        R::Exp(decay, decay, all);
        R::Sub(x, x, peak, all);
        R::Exp(x, x, all);
        R::Sub(y, y, peak, all);
        R::Exp(y, y, all);
        R::Add(den, x, y, all);
        R::Reduce<R::ReduceType::SUM, float, float, R::MaskMergeMode::ZEROING>(den0, den, all);
        R::Mul(prevSum, prevSum, decay, all);
        R::Add(den0, den0, prevSum, all);
        R::StoreAlign<float, R::StoreDist::DIST_FIRST_ELEMENT_B32>(next + h, peak, all);
        R::StoreAlign<float, R::StoreDist::DIST_FIRST_ELEMENT_B32>(next + 16 + h, den0, all);
        R::StoreAlign<float, R::StoreDist::DIST_FIRST_ELEMENT_B32>(next + 32 + h, decay, all);
        R::Cast<BF, float, BfRound>(a, x, all);
        R::Cast<BF, float, BfRound>(b, y, all);
        R::DeInterleave(packed, other, a, b);
        auto p = prob + h * 16;
        R::StoreAlign<BF, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(p, packed, 16, 1, b16);
    }
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
}

template <bool First, bool Last>
__simd_vf__ inline void Finish(__ubuf__ float *pv, __ubuf__ float *acc, __ubuf__ BF *out, __ubuf__ float *stats, uint16_t liveHeads) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    R::RegTensor<float> factor, den, one, inv, x, y, prev;
    R::RegTensor<BF> a, b, p, o;
    // The last 16 lanes of this statistics bank hold one reciprocal per head.
    constexpr int inverseOffset = 3 * HalfHeads;
    if constexpr (Last) {
        uint32_t headCount = liveHeads;
        auto activeHeads = R::UpdateMask<float>(headCount);
        R::LoadAlign(den, stats + HalfHeads);
        R::Duplicate(one, 1.F);
        R::Max(den, den, one, activeHeads);
        R::Div(inv, one, den, activeHeads);
        R::StoreAlign(stats + inverseOffset, inv, activeHeads);
        R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
    }
    for (uint16_t h = 0; h < liveHeads; ++h) {
        if constexpr (!First) {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(factor, stats + 32 + h);
        }
        if constexpr (Last) {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(inv, stats + inverseOffset + h);
        }
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            int col = h * ValueDim + group * 128;
            R::LoadAlign(x, pv + col);
            R::LoadAlign(y, pv + col + 64);
            if constexpr (!First) {
                R::LoadAlign(prev, acc + col);
                R::Mul(prev, prev, factor, all);
                R::Add(x, x, prev, all);
                R::LoadAlign(prev, acc + col + 64);
                R::Mul(prev, prev, factor, all);
                R::Add(y, y, prev, all);
            }
            if constexpr (Last) {
                R::Mul(x, x, inv, all);
                R::Mul(y, y, inv, all);
                R::Cast<BF, float, BfRound>(a, x, all);
                R::Cast<BF, float, BfRound>(b, y, all);
                R::DeInterleave(p, o, a, b);
                R::StoreAlign(out + col, p, b16);
            } else {
                R::StoreAlign(acc + col, x, all);
                R::StoreAlign(acc + col + 64, y, all);
            }
        }
    }
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
}
} // namespace qsfa_a5_bsnd
