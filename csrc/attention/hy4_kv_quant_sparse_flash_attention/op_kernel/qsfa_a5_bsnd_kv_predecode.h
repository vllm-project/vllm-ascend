// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "qsfa_a5_bsnd_service_vector.h"
namespace qsfa_a5_bsnd {
// Reused by queries in this launch. Keep the cache in ND, preserve BF16 rounding.
__simd_vf__ inline void ExpandBatch(__ubuf__ uint8_t *__restrict__ raw, __ubuf__ BF *__restrict__ dst) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    auto half = R::CreateMask<BF, R::MaskPattern::ALL>();
    auto tail = R::CreateMask<BF, R::MaskPattern::VL64>();
    R::RegTensor<float> x, y, sc;
    R::RegTensor<fp8_e4m3fn_t> f, g;
    R::RegTensor<BF> a, b, out, other;
    for (uint16_t row = 0; row < 16; ++row) {
        auto rec = raw + row * RawPitch;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            R::LoadAlign<int8_t, R::LoadDist::DIST_UNPACK4_B8>((R::RegTensor<int8_t> &)f,
                                                               (__ubuf__ int8_t *)rec + j * 128);
            R::LoadAlign<int8_t, R::LoadDist::DIST_UNPACK4_B8>((R::RegTensor<int8_t> &)g,
                                                               (__ubuf__ int8_t *)rec + j * 128 + 64);
            R::LoadAlign<float, R::LoadDist::DIST_BRC_B32>(sc, (__ubuf__ float *)(rec + 640) + j);
            R::Cast<float, fp8_e4m3fn_t, ExpandFp8>(x, f, all);
            R::Cast<float, fp8_e4m3fn_t, ExpandFp8>(y, g, all);
            R::Mul(x, x, sc, all);
            R::Mul(y, y, sc, all);
            R::Cast<BF, float, BfRound>(a, x, all);
            R::Cast<BF, float, BfRound>(b, y, all);
            R::DeInterleave(out, other, a, b);
            R::StoreAlign(dst + row * KeyDim + j * 128, out, half);
        }
        R::LoadAlign(out, (__ubuf__ BF *)(rec + 512));
        R::StoreAlign(dst + row * KeyDim + 512, out, tail);
    }
}
__aicore__ inline void Predecode(GM_ADDR packed, GM_ADDR cache, int sk) {
    const int workers = 2 * GetBlockNum();
    auto src = Global<uint8_t>(packed);
    auto out = Global<BF>(cache);
    for (int block = GetBlockIdx(), i = 0; block * 16 < sk; block += workers, ++i) {
        const int row = block * 16, n = sk - row < 16 ? sk - row : 16, bank = i & 1;
        const int raw = Ub::Raw + bank * 16 * RawPitch, norm = Ub::Pack + bank * 17 * KeyDim * 2;
        Acquire<PIPE_MTE2>(8 + bank);
        DataCopyExtParams cp{static_cast<uint16_t>(n), RecordBytes, 0, 0, 0};
        DataCopyPad(Local<uint8_t>(raw, 16 * RawPitch), src[static_cast<int64_t>(row) * RecordBytes], cp,
                    {true, 0, 16, 0});
        Release<PIPE_MTE2>(8 + bank);
        Acquire<PIPE_V>(8 + bank);
        Acquire<PIPE_V>(10 + bank);
        ExpandBatch(UbPtr<uint8_t>(raw), UbPtr<BF>(norm));
        Release<PIPE_V>(8 + bank);
        Release<PIPE_V>(10 + bank);
        Acquire<PIPE_MTE3>(10 + bank);
        DataCopy(out[static_cast<int64_t>(row) * KeyDim], Local<BF>(norm, 16 * KeyDim), n * KeyDim);
        Release<PIPE_MTE3>(10 + bank);
    }
    if (GetBlockIdx() == 0) {
        auto zeros = Local<uint16_t>(Ub::Pack, KeyDim);
        Acquire<PIPE_V>(10);
        Duplicate(zeros, static_cast<uint16_t>(0), KeyDim);
        Release<PIPE_V>(10);
        Acquire<PIPE_MTE3>(10);
        DataCopy(out[static_cast<int64_t>(sk) * KeyDim], zeros.ReinterpretCast<BF>(), KeyDim);
        Release<PIPE_MTE3>(10);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
}
// Pairs arrive in increasing GM address order. Restore original sparse column order in NZ.
__simd_vf__ inline void PackCached(__ubuf__ BF *raw, __ubuf__ BF *dst, __ubuf__ uint32_t *ids) {
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    auto h = R::CreateMask<uint16_t, R::MaskPattern::ALL>();
    auto tail = R::CreateMask<uint16_t, R::MaskPattern::VL64>();
    R::RegTensor<uint32_t> id0, id1, left, right, a, b;
    R::MaskReg reverse;
    for (uint16_t r = 0; r < 16; r += 2) {
        R::LoadAlign<uint32_t, R::LoadDist::DIST_BRC_B32>(id0, ids + r);
        R::LoadAlign<uint32_t, R::LoadDist::DIST_BRC_B32>(id1, ids + r + 1);
        R::Compare<uint32_t, CMPMODE::GT>(reverse, id0, id1, all);
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            R::LoadAlign(left, (__ubuf__ uint32_t *)(raw + r * KeyDim + j * 128));
            R::LoadAlign(right, (__ubuf__ uint32_t *)(raw + (r + 1) * KeyDim + j * 128));
            R::Select(a, right, left, reverse);
            R::Select(b, left, right, reverse);
            auto p = (__ubuf__ uint16_t *)dst + j * 128 * 17 + r * 16;
            auto q = p + 16;
            if (j == 4) {
                R::StoreAlign<uint16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                    p, (R::RegTensor<uint16_t> &)a, 17, 1, tail);
                R::StoreAlign<uint16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                    q, (R::RegTensor<uint16_t> &)b, 17, 1, tail);
            } else {
                R::StoreAlign<uint16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                    p, (R::RegTensor<uint16_t> &)a, 17, 1, h);
                R::StoreAlign<uint16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                    q, (R::RegTensor<uint16_t> &)b, 17, 1, h);
            }
        }
    }
}
// Each AIV supplies 64 records per KV tile. Queue the next 32 records while
// V converts the preceding half from ND into the Cube's blocked layout.
constexpr int CachedHalf = KTile / 4;
static_assert(2 * CachedHalf * KeyDim * sizeof(BF) <= Ub::Pack - Ub::Raw);
__aicore__ inline void FetchCachedHalf(GlobalTensor<BF> cache, int tile, int sub, int half, int sk) {
    const int bank = half & 1;
    auto ids = Local<uint32_t>(Ub::Id, TopK)[tile * KTile + sub * 64 + bank * CachedHalf];
    auto rows = Local<BF>(Ub::Raw + bank * CachedHalf * KeyDim * 2, CachedHalf * KeyDim);
    Acquire<PIPE_MTE2>(8 + bank);
    for (int row = 0; row < CachedHalf; row += 2) {
        uint32_t a = ids.GetValue(row), b = ids.GetValue(row + 1);
        if (a == ~0U)
            a = sk;
        if (b == ~0U)
            b = sk;
        const uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
        if (lo < hi) {
            DataCopyExtParams cp{2, KeyDim * sizeof(BF), (hi - lo - 1) * KeyDim * 2U, 0, 0};
            DataCopyPad(rows[row * KeyDim], cache[static_cast<uint64_t>(lo) * KeyDim], cp, {false, 0, 0, 0});
        } else {
            DataCopy(rows[row * KeyDim], cache[static_cast<uint64_t>(lo) * KeyDim], KeyDim);
            DataCopy(rows[(row + 1) * KeyDim], cache[static_cast<uint64_t>(lo) * KeyDim], KeyDim);
        }
    }
    Release<PIPE_MTE2>(8 + bank);
}
__aicore__ inline void StageCachedHalf(int tile, int sub, int half) {
    const int bank = half & 1;
    const int start = sub * 64 + bank * CachedHalf;
    auto kv = Local<BF, TPosition::A1>((tile % 3) * KvBytes, KTile * KeyDim);
    Acquire<PIPE_V>(8 + bank);
#pragma unroll
    for (int chunk = 0; chunk < CachedHalf / 16; ++chunk) {
        const int pack = Ub::Pack + chunk * 17 * KeyDim * 2;
        const int raw = Ub::Raw + (bank * CachedHalf + chunk * 16) * KeyDim * 2;
        Acquire<PIPE_V>(10 + chunk);
        PackCached(UbPtr<BF>(raw), UbPtr<BF>(pack), UbPtr<uint32_t>(Ub::Id) + tile * KTile + start + chunk * 16);
        Release<PIPE_V>(10 + chunk);
        Acquire<PIPE_MTE3>(10 + chunk);
        if (half == 0 && chunk == 0)
            Receive<PIPE_MTE3>(KvSlot + tile % 3);
        DataCopy(kv[(start + chunk * 16) * 16], Local<BF>(pack, 17 * KeyDim), {36, 16, 1, 112});
        Release<PIPE_MTE3>(10 + chunk);
    }
    Release<PIPE_V>(8 + bank);
    if (half == 1)
        Send<PIPE_MTE3>(KvSlot + tile % 3);
}
__aicore__ inline void StageCachedTile(GlobalTensor<BF> cache, int tile, int tiles, int sub, int sk) {
    StageCachedHalf(tile, sub, 0);
    if (tile + 1 < tiles)
        FetchCachedHalf(cache, tile + 1, sub, 0, sk);
    StageCachedHalf(tile, sub, 1);
    if (tile + 1 < tiles)
        FetchCachedHalf(cache, tile + 1, sub, 1, sk);
}
} // namespace qsfa_a5_bsnd
