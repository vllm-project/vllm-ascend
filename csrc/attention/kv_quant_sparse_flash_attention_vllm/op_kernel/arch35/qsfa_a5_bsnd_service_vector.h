// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "qsfa_a5_bsnd_service_cube.h"

namespace qsfa_a5_bsnd {
namespace R = AscendC::MicroAPI;
constexpr float InitialMax = -3.402823466e38F;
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
template <bool Trim, bool SortPairs = false>
__simd_vf__ inline void ResolveIds(__ubuf__ uint32_t *ids, __ubuf__ float *bias, __ubuf__ int32_t *count,
                                   uint32_t visible) {
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> id, safe, invalid, zero, latest, block, selected;
    R::RegTensor<float> minusInf, noBias, w;
    R::MaskReg live;
    R::Duplicate(invalid, ~0U);
    R::Duplicate(zero, 0U);
    R::Duplicate(latest, 0U);
    R::Duplicate(noBias, 0.F);
    R::Duplicate(minusInf, Excluded);
    for (uint16_t c = 0; c < TopK / 64; ++c) {
        R::LoadAlign(id, ids + c * 64);
        if constexpr (SortPairs) {
            // QK, the mask and PV use the same permutation within this 128-column tile.
            R::RegTensor<uint32_t> even, odd, lo, hi, upper;
            R::DeInterleave(even, odd, id, id);
            R::Min(lo, even, odd, all);
            R::Max(hi, even, odd, all);
            R::Interleave(id, upper, lo, hi);
        }
        R::CompareScalar<uint32_t, CMPMODE::LT>(live, id, visible, all);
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
    R::LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

// 16 records, NZ block pitch 17. Zero excluded lanes before the Cube sees K/V,
// including the case where the gathered dummy record contains a NaN.
template <bool AdjacentBytes>
__simd_vf__ inline void PackRecords(__ubuf__ uint8_t *raw, __ubuf__ BF *dst, __ubuf__ float *bias) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    auto bytes = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
    auto ropeMask = R::CreateMask<BF, R::MaskPattern::VL64>();
    R::RegTensor<float> scale, x, y;
    R::RegTensor<BF> a, b, packed, rope, zero;
    R::MaskReg valid16;
    R::Duplicate<uint16_t>((R::RegTensor<uint16_t> &)zero, static_cast<uint16_t>(0));
    for (uint16_t row = 0; row < 16; ++row) {
        auto rec = raw + row * RawPitch;

        // Bias is +0 or -inf. Its upper 16 bits distinguish the two values.
        R::RegTensor<uint16_t> tag16;
        if constexpr (!AdjacentBytes) {
            R::LoadAlign<uint16_t, R::LoadDist::DIST_BRC_B16>(tag16, (__ubuf__ uint16_t *)(bias + row) + 1);
            R::CompareScalar<uint16_t, CMPMODE::EQ>(valid16, tag16, static_cast<uint16_t>(0), b16);
        }
        R::MaskReg live32;
        if constexpr (AdjacentBytes) {
            R::RegTensor<uint32_t> tag32;
            R::LoadAlign<uint32_t, R::LoadDist::DIST_BRC_B32>(tag32, (__ubuf__ uint32_t *)(bias + row));
            R::CompareScalar<uint32_t, CMPMODE::EQ>(live32, tag32, 0U, all);
        }
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(scale, (__ubuf__ float *)(rec + 640) + group);
            if constexpr (AdjacentBytes) {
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
            } else {
                R::RegTensor<fp8_e4m3fn_t> f0, f1;
                R::RegTensor<BF> other;
                R::LoadAlign<int8_t, R::LoadDist::DIST_UNPACK4_B8>((R::RegTensor<int8_t> &)f0,
                                                                   (__ubuf__ int8_t *)rec + group * 128);
                R::LoadAlign<int8_t, R::LoadDist::DIST_UNPACK4_B8>((R::RegTensor<int8_t> &)f1,
                                                                   (__ubuf__ int8_t *)rec + group * 128 + 64);
                R::Cast<float, fp8_e4m3fn_t, ExpandFp8>(x, f0, all);
                R::Cast<float, fp8_e4m3fn_t, ExpandFp8>(y, f1, all);
                R::Mul(x, x, scale, all);
                R::Mul(y, y, scale, all);
                R::Cast<BF, float, BfRound>(a, x, all);
                R::Cast<BF, float, BfRound>(b, y, all);
                R::DeInterleave(packed, other, a, b);
                R::Select<uint16_t>((R::RegTensor<uint16_t> &)packed, (R::RegTensor<uint16_t> &)packed,
                                    (R::RegTensor<uint16_t> &)zero, valid16);
            }
            auto out = dst + group * 128 * 17 + row * 16;
            R::StoreAlign<BF, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(out, packed, 17, 1,
                                                                                                  b16);
        }
        R::LoadAlign(rope, (__ubuf__ BF *)(rec + 512));
        if constexpr (AdjacentBytes) {
            R::Select<uint32_t>((R::RegTensor<uint32_t> &)rope, (R::RegTensor<uint32_t> &)rope,
                                (R::RegTensor<uint32_t> &)zero, live32);
        } else {
            R::Select<uint16_t>((R::RegTensor<uint16_t> &)rope, (R::RegTensor<uint16_t> &)rope,
                                (R::RegTensor<uint16_t> &)zero, valid16);
        }
        auto out = dst + 512 * 17 + row * 16;
        R::StoreAlign<BF, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(out, rope, 17, 1,
                                                                                              ropeMask);
    }
}

// Statistics occupy two alternating banks. Each AIV owns 16 query heads.
template <bool First, bool WithSink>
__simd_vf__ inline void Softmax(__ubuf__ float *scores, __ubuf__ float *bias, __ubuf__ BF *prob, __ubuf__ float *old,
                                __ubuf__ float *next, float scale, __ubuf__ float *sinks) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    R::RegTensor<float> w0, w1, x, y, prevMax, prevSum, peak, peak0, decay, den, den0;
    R::RegTensor<BF> a, b, packed, other;
    R::LoadAlign(w0, bias);
    R::LoadAlign(w1, bias + 64);
    for (uint16_t h = 0; h < HalfHeads; ++h) {
        if constexpr (First) {
            if constexpr (WithSink) {
                R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(prevMax, sinks + h);
                R::Duplicate(prevSum, 1.F);
            } else {
                R::Duplicate(prevMax, InitialMax);
                R::Duplicate(prevSum, 0.F);
            }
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
    R::LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

template <bool First, bool Last>
__simd_vf__ inline void Finish(__ubuf__ float *pv, __ubuf__ float *acc, __ubuf__ BF *out, __ubuf__ float *stats) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto b16 = R::CreateMask<BF, R::MaskPattern::ALL>();
    R::RegTensor<float> factor, den, one, inv, x, y, prev;
    R::RegTensor<BF> a, b, p, o;
    // The last 16 lanes of this statistics bank hold one reciprocal per head.
    constexpr int inverseOffset = 3 * HalfHeads;
    if constexpr (Last) {
        uint32_t headCount = HalfHeads;
        auto activeHeads = R::UpdateMask<float>(headCount);
        R::LoadAlign(den, stats + HalfHeads);
        R::Duplicate(one, 1.F);
        R::Max(den, den, one, activeHeads);
        R::Div(inv, one, den, activeHeads);
        R::StoreAlign(stats + inverseOffset, inv, activeHeads);
        R::LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t h = 0; h < HalfHeads; ++h) {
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
    R::LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}
} // namespace qsfa_a5_bsnd
