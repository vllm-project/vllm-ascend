/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"

namespace {

// Converts a packed (int32 global_id, uint32 score_bits) pair into a single
// order-preserving uint64_t key: candidate A beats B in (valid, score DESC,
// id ASC) iff Key(A) > Key(B). Canonicalizes -0.0f == +0.0f without soft-float.
__aicore__ inline uint64_t PackedPairToKey(uint64_t pair, int32_t &out_id)
{
    int32_t id = static_cast<int32_t>(pair & 0xFFFFFFFFull);
    uint32_t bits = static_cast<uint32_t>(pair >> 32u);
    out_id = id;
    if (id < 0 || (((bits >> 23u) & 0xFFu) >= 255u)) {
        return 0ull;
    }
    if ((bits & 0x7FFFFFFFu) == 0u) {
        bits = 0u;
    }
    int32_t s = static_cast<int32_t>(bits);
    int32_t ord = (s < 0) ? (s ^ 0x7FFFFFFF) : s;
    uint32_t uord = static_cast<uint32_t>(ord) ^ 0x80000000u;
    uint32_t uid = 0x7FFFFFFFu - static_cast<uint32_t>(id);
    return (static_cast<uint64_t>(uord) << 32u) | static_cast<uint64_t>(uid);
}

__aicore__ inline uint64_t PackedPairToKeyOnly(uint64_t pair)
{
    int32_t id = 0;
    return PackedPairToKey(pair, id);
}

// Binary search in a descending-key sorted UB slice [lo, hi) for the number of
// entries strictly greater than pivot_key.
__aicore__ inline uint32_t BSearchStrictlyBetterUB(
    const AscendC::LocalTensor<uint64_t> &ub,
    uint32_t base_off,
    uint32_t lo,
    uint32_t hi,
    uint64_t pivot_key)
{
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        uint64_t k = PackedPairToKeyOnly(ub.GetValue(base_off + mid));
        if (k > pivot_key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__aicore__ inline bool IsPow2(uint32_t x)
{
    return x > 0u && ((x & (x - 1u)) == 0u);
}

__aicore__ inline uint32_t Log2Pow2(uint32_t x)
{
    return 31u - static_cast<uint32_t>(__builtin_clz(x));
}

}  // namespace

// Pure AIV owner-prefix merge for presorted, owner-sharded Top-K candidates.
// packed: int32 [world * rows, k, 2] contiguous (k % 64 == 0, k <= 2048, 1 <= world <= 32)
// output: int32 [rows, 1, k] contiguous
extern "C" __global__ __aicore__ void sharded_indexer_merge_owner(
    __gm__ void* packed_ptr,
    __gm__ void* output_ptr,
    uint32_t rows,
    uint32_t world,
    uint32_t owner,
    uint32_t interleave,
    uint32_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t MAX_WORLD = 32u;
    const uint32_t prefetch_n = (world <= 8u) ? ((k < 512u) ? k : 512u)
                              : (world <= 16u) ? ((k < 256u) ? k : 256u)
                              : ((k < 128u) ? k : 128u);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ownBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> peerTopBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> skewBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp2Buf;

    pipe.InitBuffer(ownBuf, k * sizeof(uint64_t));
    pipe.InitBuffer(peerTopBuf, world * prefetch_n * sizeof(uint64_t));
    pipe.InitBuffer(skewBuf, k * sizeof(uint64_t));
    pipe.InitBuffer(outBuf, k * sizeof(int32_t));
    pipe.InitBuffer(tmp1Buf, k * sizeof(int32_t));
    pipe.InitBuffer(tmp2Buf, k * sizeof(int32_t));

    AscendC::GlobalTensor<uint64_t> packedGm;
    AscendC::GlobalTensor<int32_t> outGm;
    packedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(packed_ptr));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(output_ptr));

    AscendC::LocalTensor<uint64_t> ubOwnU64 = ownBuf.Get<uint64_t>();
    AscendC::LocalTensor<int32_t> ubOwnI32 = ownBuf.Get<int32_t>();
    AscendC::LocalTensor<uint64_t> ubPeerTop = peerTopBuf.Get<uint64_t>();
    AscendC::LocalTensor<uint64_t> ubSkew = skewBuf.Get<uint64_t>();
    AscendC::LocalTensor<int32_t> ubOutI32 = outBuf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> ubTmp1 = tmp1Buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> ubTmp2 = tmp2Buf.Get<int32_t>();

    const bool fast_pow2 = IsPow2(world) && IsPow2(interleave);
    const uint32_t log_w = fast_pow2 ? Log2Pow2(world) : 0u;
    const uint32_t log_i = fast_pow2 ? Log2Pow2(interleave) : 0u;
    const uint32_t block_idx = AscendC::GetBlockIdx();
    const uint32_t block_num = AscendC::GetBlockNum();

    uint32_t peer_lo[MAX_WORLD];
    uint32_t peer_hi[MAX_WORLD];
    uint32_t peer_cnt[MAX_WORLD];
    uint64_t peer_tail_key[MAX_WORLD];

    for (uint32_t row = block_idx; row < rows; row += block_num) {
        const uint64_t own_gm_off = (static_cast<uint64_t>(owner) * rows + row) * k;
        AscendC::DataCopy(ubOwnU64, packedGm[own_gm_off], k);
        for (uint32_t r = 0u; r < world; ++r) {
            if (r == owner) {
                continue;
            }
            const uint64_t peer_gm_off = (static_cast<uint64_t>(r) * rows + row) * k;
            AscendC::DataCopy(ubPeerTop[r * prefetch_n], packedGm[peer_gm_off], prefetch_n);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t u_lo = 0u;
        uint32_t u_hi = k;
        while (u_lo < u_hi) {
            uint32_t mid = (u_lo + u_hi) >> 1u;
            if (PackedPairToKeyOnly(ubOwnU64.GetValue(mid)) != 0ull) {
                u_lo = mid + 1u;
            } else {
                u_hi = mid;
            }
        }
        const uint32_t init_upper = u_lo;
        uint32_t upper = init_upper;
        uint32_t lower = 0u;

        if (upper > 0u) {
            int32_t head_id = 0;
            int32_t tail_id = 0;
            uint64_t head_key = PackedPairToKey(ubOwnU64.GetValue(0u), head_id);
            uint64_t tail_key = PackedPairToKey(ubOwnU64.GetValue(upper - 1u), tail_id);
            uint32_t head_uord = static_cast<uint32_t>(head_key >> 32u);
            uint32_t tail_uord = static_cast<uint32_t>(tail_key >> 32u);
            bool equal_scores = (head_uord == tail_uord);

            bool any_peer_beats_tail = false;
            uint32_t peer_peak_uord = 0u;
            for (uint32_t r = 0u; r < world; ++r) {
                if (r == owner) {
                    continue;
                }
                uint64_t ph_key = PackedPairToKeyOnly(ubPeerTop.GetValue(r * prefetch_n));
                if (ph_key > tail_key) {
                    any_peer_beats_tail = true;
                }
                uint32_t ph_uord = static_cast<uint32_t>(ph_key >> 32u);
                if (ph_uord > peer_peak_uord) {
                    peer_peak_uord = ph_uord;
                }
                peer_lo[r] = 0u;
                peer_hi[r] = (ph_key == 0ull) ? 0u : k;
                peer_tail_key[r] =
                    (ph_key == 0ull) ? 0ull : PackedPairToKeyOnly(ubPeerTop.GetValue(r * prefetch_n + prefetch_n - 1u));
            }

            if (!any_peer_beats_tail) {
                lower = upper;
            } else {
                bool skewed = (peer_peak_uord > head_uord) && ((peer_peak_uord - head_uord) > (head_uord - tail_uord));
                uint32_t pivot = skewed ? 0u : ((k / world < upper - 1u) ? (k / world) : (upper - 1u));
                uint32_t skew_loaded_rank = 0xFFFFFFFFu;

                for (uint32_t iter = 0u; (lower < upper) && (iter < 16u); ++iter) {
                    int32_t pivot_id = 0;
                    uint64_t pivot_key = PackedPairToKey(ubOwnU64.GetValue(pivot), pivot_id);
                    bool pivot_valid = (pivot_key != 0ull);

                    uint32_t count = pivot;
                    for (uint32_t r = 0u; r < world; ++r) {
                        if (r == owner) {
                            continue;
                        }
                        uint32_t rlo = peer_lo[r];
                        uint32_t rhi = peer_hi[r];
                        uint32_t cr;
                        if (rlo >= rhi) {
                            cr = rlo;
                        } else if (rhi <= prefetch_n || pivot_key >= peer_tail_key[r]) {
                            uint32_t hi_cap = (rhi < prefetch_n) ? rhi : prefetch_n;
                            cr = BSearchStrictlyBetterUB(ubPeerTop, r * prefetch_n, rlo, hi_cap, pivot_key);
                        } else {
                            if (skew_loaded_rank != r) {
                                const uint64_t peer_gm_off = (static_cast<uint64_t>(r) * rows + row) * k;
                                AscendC::DataCopy(ubSkew, packedGm[peer_gm_off], k);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                                skew_loaded_rank = r;
                            }
                            uint32_t lo_start = (rlo > prefetch_n) ? rlo : prefetch_n;
                            cr = BSearchStrictlyBetterUB(ubSkew, 0u, lo_start, rhi, pivot_key);
                        }
                        peer_cnt[r] = cr;
                        count += cr;
                    }

                    bool selected = pivot_valid && (count < k);
                    uint32_t peer_sum = count - pivot;
                    int32_t jump_i = static_cast<int32_t>(k) - static_cast<int32_t>(peer_sum);
                    uint32_t jump_clamped = (jump_i < 0) ? 0u : static_cast<uint32_t>(jump_i);

                    if (selected) {
                        lower = pivot + 1u;
                        if (jump_clamped < upper) {
                            upper = jump_clamped;
                        }
                        for (uint32_t r = 0u; r < world; ++r) {
                            if (r != owner && peer_cnt[r] > peer_lo[r]) {
                                peer_lo[r] = peer_cnt[r];
                            }
                        }
                    } else {
                        if (pivot_valid && jump_clamped > lower) {
                            lower = jump_clamped;
                        }
                        upper = pivot;
                        for (uint32_t r = 0u; r < world; ++r) {
                            if (r != owner && peer_cnt[r] < peer_hi[r]) {
                                peer_hi[r] = peer_cnt[r];
                            }
                        }
                    }

                    if (equal_scores && pivot_valid && (lower < upper)) {
                        int32_t blk_begin =
                            (pivot_id / static_cast<int32_t>(interleave)) * static_cast<int32_t>(interleave);
                        int32_t blk_last = blk_begin + static_cast<int32_t>(interleave) - 1;
                        uint32_t bs_lo = 0u;
                        uint32_t bs_hi = init_upper;
                        while (bs_lo < bs_hi) {
                            uint32_t m = (bs_lo + bs_hi) >> 1u;
                            int32_t mid_id = static_cast<int32_t>(ubOwnU64.GetValue(m) & 0xFFFFFFFFull);
                            if (mid_id < blk_begin) {
                                bs_lo = m + 1u;
                            } else {
                                bs_hi = m;
                            }
                        }
                        uint32_t block_start = bs_lo;

                        uint32_t be_lo = block_start;
                        uint32_t be_hi = init_upper;
                        while (be_lo < be_hi) {
                            uint32_t m = (be_lo + be_hi) >> 1u;
                            int32_t mid_id = static_cast<int32_t>(ubOwnU64.GetValue(m) & 0xFFFFFFFFull);
                            if (mid_id <= blk_last) {
                                be_lo = m + 1u;
                            } else {
                                be_hi = m;
                            }
                        }
                        uint32_t block_end = be_lo;

                        if (jump_i >= static_cast<int32_t>(block_start) && jump_i <= static_cast<int32_t>(block_end)) {
                            lower = static_cast<uint32_t>(jump_i);
                            upper = lower;
                        } else if (jump_i > static_cast<int32_t>(block_end)) {
                            if (block_end > lower) {
                                lower = block_end;
                            }
                        } else {
                            if (block_start < upper) {
                                upper = block_start;
                            }
                        }
                    }

                    if (lower < upper) {
                        if (iter < 2u) {
                            int32_t diff = static_cast<int32_t>(k) - static_cast<int32_t>(count);
                            int32_t est = static_cast<int32_t>(pivot) + diff / static_cast<int32_t>(world);
                            if (est < static_cast<int32_t>(lower)) {
                                est = static_cast<int32_t>(lower);
                            }
                            if (est > static_cast<int32_t>(upper) - 1) {
                                est = static_cast<int32_t>(upper) - 1;
                            }
                            pivot = static_cast<uint32_t>(est);
                        } else {
                            pivot = (lower + upper) >> 1u;
                        }
                    }
                }
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        if (lower == 0u) {
            AscendC::Duplicate<int32_t>(ubOutI32, -1, k);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        } else if (fast_pow2) {
            uint32_t vec_n = (lower + 63u) & ~63u;
            if (vec_n > k) {
                vec_n = k;
            }
            uint64_t rsvd_cnt = 0;
            AscendC::GatherMaskParams gm_params;
            gm_params.repeatTimes = 1;
            gm_params.src0BlockStride = 1;
            gm_params.src0RepeatStride = 8;
            gm_params.src1RepeatStride = 0;
            AscendC::GatherMask(ubOutI32, ubOwnI32, static_cast<uint8_t>(1), true, 2u * vec_n, gm_params, rsvd_cnt);
            AscendC::PipeBarrier<PIPE_V>();

            if (log_w > 0u) {
                if (log_i == 0u) {
                    AscendC::ShiftRight(ubOutI32, ubOutI32, static_cast<int32_t>(log_w), vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::ShiftRight(ubTmp1, ubOutI32, static_cast<int32_t>(log_i), vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ShiftRight(ubTmp2, ubTmp1, static_cast<int32_t>(log_w), vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ShiftLeft(ubTmp1, ubTmp1, static_cast<int32_t>(log_i), vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub(ubOutI32, ubOutI32, ubTmp1, vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ShiftLeft(ubTmp2, ubTmp2, static_cast<int32_t>(log_i), vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubOutI32, ubOutI32, ubTmp2, vec_n);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            uint32_t tail_aligned = (lower + 7u) & ~7u;
            if (tail_aligned < k) {
                AscendC::Duplicate<int32_t>(ubOutI32[tail_aligned], -1, k - tail_aligned);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t c = lower; c < tail_aligned && c < k; ++c) {
                ubOutI32.SetValue(c, -1);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        } else {
            AscendC::Duplicate<int32_t>(ubOutI32, -1, k);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t c = 0u; c < lower; ++c) {
                int32_t gid = static_cast<int32_t>(ubOwnU64.GetValue(c) & 0xFFFFFFFFull);
                int32_t blk = gid / static_cast<int32_t>(interleave);
                int32_t loc = (blk / static_cast<int32_t>(world)) * static_cast<int32_t>(interleave) +
                              (gid - blk * static_cast<int32_t>(interleave));
                ubOutI32.SetValue(c, loc);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        }

        AscendC::DataCopy(outGm[static_cast<uint64_t>(row) * k], ubOutI32, k);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

namespace vllm_ascend {

void sharded_indexer_merge_owner_impl(
    void *stream,
    void *packed,
    void *output,
    uint32_t rows,
    uint32_t world,
    uint32_t owner,
    uint32_t interleave,
    uint32_t k,
    uint32_t aiv_num)
{
    uint32_t block_dim = (rows < aiv_num) ? rows : aiv_num;
    if (block_dim == 0u) {
        return;
    }
    sharded_indexer_merge_owner<<<block_dim, nullptr, stream>>>(
        packed,
        output,
        rows,
        world,
        owner,
        interleave,
        k);
}

}  // namespace vllm_ascend
