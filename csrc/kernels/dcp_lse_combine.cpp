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

// Branchless exact BF16 -> uint32 decode for encoded byte values in [0, 255].
__aicore__ inline uint32_t Bf16U8ToU32(uint16_t b)
{
    if (b < 0x3F80u) {
        return 0u;
    }
    uint32_t e = b >> 7u;
    uint32_t m = 0x80u | (b & 0x7Fu);
    return (e <= 134u) ? (m >> (134u - e)) : (m << (e - 134u));
}

// Branchless exact BF16 -> int32 decode for encoded sign/exponent code in [-256, +256].
__aicore__ inline int32_t Bf16CodeToI32(uint16_t b)
{
    uint32_t mag = b & 0x7FFFu;
    if (mag < 0x3F80u) {
        return 0;
    }
    uint32_t e = mag >> 7u;
    uint32_t m = 0x80u | (mag & 0x7Fu);
    uint32_t val = (e <= 135u) ? ((m << 1u) >> (135u - e)) : (m << (e - 134u));
    return ((b & 0x8000u) != 0u) ? -static_cast<int32_t>(val) : static_cast<int32_t>(val);
}

// Single 64-bit packed UB load decode into exact IEEE-754 FP32 bits.
__aicore__ inline bool DecodeLsePacked64ToBits(uint64_t p, uint32_t &out_bits)
{
    int32_t code = Bf16CodeToI32(static_cast<uint16_t>(p & 0xFFFFu));
    if (code == 0) {
        out_bits = 0u;
        return false;
    }
    uint32_t hi = Bf16U8ToU32(static_cast<uint16_t>((p >> 16u) & 0xFFFFu));
    uint32_t mid = Bf16U8ToU32(static_cast<uint16_t>((p >> 32u) & 0xFFFFu));
    uint32_t lo = Bf16U8ToU32(static_cast<uint16_t>((p >> 48u) & 0xFFFFu));
    uint32_t sig = (hi << 16u) | (mid << 8u) | lo;
    uint32_t abs_c = static_cast<uint32_t>(code < 0 ? -code : code);
    uint32_t exp_u = (abs_c > 2u) ? (abs_c - 2u) : 0u;
    uint32_t mag_bits = (sig != 0u) ? ((exp_u << 23u) + sig) : 0u;
    uint32_t bits = (code < 0) ? (mag_bits | 0x80000000u) : mag_bits;
    out_bits = bits;
    return ((bits >> 23u) & 0xFFu) < 255u;
}

__aicore__ inline int32_t FloatBitsToOrderedI32(uint32_t u)
{
    int32_t s = static_cast<int32_t>(u);
    return (s < 0) ? (s ^ 0x7FFFFFFF) : s;
}

__aicore__ inline void IssueCombineCopyIn(
    const AscendC::LocalTensor<uint16_t> &ubIn,
    const AscendC::LocalTensor<uint32_t> &ubLocLseU32,
    const AscendC::LocalTensor<uint8_t> &ubLocMask,
    const AscendC::GlobalTensor<uint16_t> &recvGm,
    const AscendC::GlobalTensor<uint16_t> &locOutGm,
    const AscendC::GlobalTensor<uint32_t> &locLseGmU32,
    const AscendC::GlobalTensor<uint8_t> &maskGm,
    uint32_t row_idx,
    uint32_t num_tokens,
    uint32_t dcp_size,
    uint32_t head_dim,
    uint32_t packed_dim,
    uint32_t aligned_cols,
    uint64_t recv_sr,
    uint64_t recv_sh,
    uint64_t recv_st,
    uint64_t loc_st,
    uint64_t loc_sh,
    uint64_t loc_lse_st,
    uint64_t loc_lse_sh,
    uint32_t has_local,
    uint32_t has_local_mask,
    bool single_burst,
    uint32_t rank_gap_bytes,
    event_t ev)
{
    const uint32_t h = row_idx / num_tokens;
    const uint32_t t = row_idx % num_tokens;
    const uint64_t base_off = h * recv_sh + t * recv_st;
    if (single_burst) {
        AscendC::DataCopyExtParams cp{
            static_cast<uint16_t>(dcp_size),
            static_cast<uint32_t>(packed_dim * sizeof(uint16_t)),
            rank_gap_bytes,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(ubIn, recvGm[base_off], cp, pad);
    } else {
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(packed_dim * sizeof(uint16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
        for (uint32_t r = 0u; r < dcp_size; ++r) {
            AscendC::DataCopyPad(ubIn[r * aligned_cols], recvGm[r * recv_sr + base_off], cp, pad);
        }
    }
    if (has_local != 0u) {
        AscendC::DataCopyExtParams lop{1, static_cast<uint32_t>(head_dim * sizeof(uint16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint16_t> lopad{false, 0, 0, 0};
        AscendC::DataCopyPad(ubIn[dcp_size * aligned_cols], locOutGm[t * loc_st + h * loc_sh], lop, lopad);
        AscendC::DataCopyExtParams lp{1, static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint32_t> lpad{false, 0, 0, 0};
        AscendC::DataCopyPad(ubLocLseU32, locLseGmU32[t * loc_lse_st + h * loc_lse_sh], lp, lpad);
        if (has_local_mask != 0u) {
            AscendC::DataCopyExtParams mp{1, 1u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint8_t> mpad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubLocMask, maskGm[t], mp, mpad);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
}

__aicore__ inline void ProcessOneCombineRow(
    const AscendC::LocalTensor<bfloat16_t> &ubInBf16,
    const AscendC::LocalTensor<bfloat16_t> &ubOutBf16,
    const AscendC::LocalTensor<uint16_t> &ubOutU16,
    __ubuf__ uint64_t *in_u64_ptr,
    __ubuf__ uint32_t *loc_lse_ptr,
    __ubuf__ uint8_t *loc_mask_ptr,
    __ubuf__ uint64_t *lse_u64_ptr,
    __ubuf__ uint64_t *msk_u64_ptr,
    __ubuf__ uint64_t *w_u64_ptr,
    const AscendC::LocalTensor<float> &lseFp32,
    const AscendC::LocalTensor<float> &wFp32,
    const AscendC::LocalTensor<float> &maskVecF,
    const AscendC::LocalTensor<float> &redFp32,
    const AscendC::LocalTensor<float> &oneFp32,
    const AscendC::LocalTensor<float> &acc0,
    const AscendC::LocalTensor<float> &acc1,
    const AscendC::LocalTensor<float> &acc2,
    const AscendC::LocalTensor<float> &acc3,
    const AscendC::LocalTensor<float> &tmpFp32,
    const AscendC::GlobalTensor<uint16_t> &outGm,
    uint32_t row,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t dcp_size,
    uint32_t total_entries,
    uint32_t head_dim,
    uint32_t aligned_cols,
    uint32_t u64_stride,
    uint32_t u64_head_off,
    uint32_t has_local,
    uint32_t has_local_mask,
    event_t ev)
{
    constexpr uint32_t MAX_ENTRIES = 32u;
    const uint32_t h = row / num_tokens;
    const uint32_t t = row % num_tokens;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev);

    uint32_t active_ranks[MAX_ENTRIES];
    float active_w[MAX_ENTRIES];
    uint32_t lse_arr[MAX_ENTRIES];
    uint32_t msk_arr[MAX_ENTRIES];

    uint32_t max_bits = 0u;
    int32_t max_ord = -2147483647 - 1;
    uint32_t n_valid = 0u;

    uint32_t u64_pos = u64_head_off;
    for (uint32_t r = 0u; r < dcp_size; ++r) {
        uint64_t p = in_u64_ptr[u64_pos];
        u64_pos += u64_stride;
        uint32_t bits_r = 0u;
        if (DecodeLsePacked64ToBits(p, bits_r)) {
            active_ranks[n_valid++] = r;
            lse_arr[r] = bits_r;
            msk_arr[r] = 0x3F800000u;
            int32_t ord = FloatBitsToOrderedI32(bits_r);
            if (ord > max_ord) {
                max_ord = ord;
                max_bits = bits_r;
            }
        } else {
            lse_arr[r] = 0u;
            msk_arr[r] = 0u;
        }
    }
    if (has_local != 0u) {
        uint32_t loc_bits = loc_lse_ptr[0];
        bool ok = (((loc_bits >> 23u) & 0xFFu) < 255u);
        if (has_local_mask != 0u && loc_mask_ptr[0] != 0u) {
            ok = false;
        }
        if (ok) {
            active_ranks[n_valid++] = dcp_size;
            lse_arr[dcp_size] = loc_bits;
            msk_arr[dcp_size] = 0x3F800000u;
            int32_t ord = FloatBitsToOrderedI32(loc_bits);
            if (ord > max_ord) {
                max_ord = ord;
                max_bits = loc_bits;
            }
        } else {
            lse_arr[dcp_size] = 0u;
            msk_arr[dcp_size] = 0u;
        }
    }
    // Fill invalid and padding lanes with max_bits (mask=0) so (lse - max) == 0
    // and exp(0) * 0 == 0, preventing exp(+inf) * 0 == NaN when max_bits << 0.
    for (uint32_t k = 0u; k < total_entries; ++k) {
        if (msk_arr[k] == 0u) {
            lse_arr[k] = max_bits;
        }
    }
    if ((total_entries & 1u) != 0u) {
        lse_arr[total_entries] = max_bits;
        msk_arr[total_entries] = 0u;
    }

    const uint32_t pairs = (total_entries + 1u) >> 1u;
    for (uint32_t p = 0u; p < pairs; ++p) {
        lse_u64_ptr[p] =
            static_cast<uint64_t>(lse_arr[2u * p]) | (static_cast<uint64_t>(lse_arr[2u * p + 1u]) << 32u);
        msk_u64_ptr[p] =
            static_cast<uint64_t>(msk_arr[2u * p]) | (static_cast<uint64_t>(msk_arr[2u * p + 1u]) << 32u);
    }
    const uint64_t max_pair = static_cast<uint64_t>(max_bits) | (static_cast<uint64_t>(max_bits) << 32u);
    for (uint32_t p = pairs; p < (MAX_ENTRIES >> 1u); ++p) {
        lse_u64_ptr[p] = max_pair;
        msk_u64_ptr[p] = 0ull;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);

    if (n_valid == 0u) {
        AscendC::Duplicate<float>(acc0, 0.0f, head_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
    } else {
        union {
            uint32_t u;
            float f;
        } neg_max_u;
        neg_max_u.u = max_bits ^ 0x80000000u;

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

        AscendC::Adds(wFp32, lseFp32, neg_max_u.f, MAX_ENTRIES);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(wFp32, wFp32, MAX_ENTRIES);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(wFp32, wFp32, maskVecF, MAX_ENTRIES);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redFp32, wFp32, MAX_ENTRIES, 1, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        // Full 24-bit FP32 Div (Reciprocal only has ~14-bit precision on dav_c220).
        AscendC::Div(redFp32, oneFp32, redFp32, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        float inv_sum = *reinterpret_cast<__ubuf__ float *>(redFp32.GetPhyAddr());
        AscendC::Muls(wFp32, wFp32, inv_sum, MAX_ENTRIES);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        uint32_t w_arr[MAX_ENTRIES];
        for (uint32_t p = 0u; p < pairs; ++p) {
            uint64_t wp = w_u64_ptr[p];
            w_arr[2u * p] = static_cast<uint32_t>(wp & 0xFFFFFFFFu);
            w_arr[2u * p + 1u] = static_cast<uint32_t>(wp >> 32u);
        }

        uint32_t n_nz = 0u;
        for (uint32_t k = 0u; k < n_valid; ++k) {
            uint32_t r = active_ranks[k];
            uint32_t wu = w_arr[r];
            if ((wu & 0x7FFFFFFFu) != 0u) {
                active_ranks[n_nz] = r;
                union {
                    uint32_t u;
                    float f;
                } wf;
                wf.u = wu;
                active_w[n_nz] = wf.f;
                n_nz++;
            }
        }

        // 4-way independent FP32 accumulators eliminate 3/4 of PipeBarrier<PIPE_V> stalls.
        if (n_nz >= 4u) {
            AscendC::Cast(tmpFp32[0], ubInBf16[active_ranks[0u] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
            AscendC::Cast(
                tmpFp32[head_dim], ubInBf16[active_ranks[1u] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
            AscendC::Cast(
                tmpFp32[2u * head_dim], ubInBf16[active_ranks[2u] * aligned_cols], AscendC::RoundMode::CAST_NONE,
                head_dim);
            AscendC::Cast(
                tmpFp32[3u * head_dim], ubInBf16[active_ranks[3u] * aligned_cols], AscendC::RoundMode::CAST_NONE,
                head_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(acc0, tmpFp32[0], active_w[0u], head_dim);
            AscendC::Muls(acc1, tmpFp32[head_dim], active_w[1u], head_dim);
            AscendC::Muls(acc2, tmpFp32[2u * head_dim], active_w[2u], head_dim);
            AscendC::Muls(acc3, tmpFp32[3u * head_dim], active_w[3u], head_dim);
            AscendC::PipeBarrier<PIPE_V>();

            uint32_t k = 4u;
            for (; k + 4u <= n_nz; k += 4u) {
                AscendC::Cast(
                    tmpFp32[0], ubInBf16[active_ranks[k + 0u] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
                AscendC::Cast(
                    tmpFp32[head_dim], ubInBf16[active_ranks[k + 1u] * aligned_cols], AscendC::RoundMode::CAST_NONE,
                    head_dim);
                AscendC::Cast(
                    tmpFp32[2u * head_dim], ubInBf16[active_ranks[k + 2u] * aligned_cols],
                    AscendC::RoundMode::CAST_NONE, head_dim);
                AscendC::Cast(
                    tmpFp32[3u * head_dim], ubInBf16[active_ranks[k + 3u] * aligned_cols],
                    AscendC::RoundMode::CAST_NONE, head_dim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(acc0, tmpFp32[0], active_w[k + 0u], head_dim);
                AscendC::Axpy(acc1, tmpFp32[head_dim], active_w[k + 1u], head_dim);
                AscendC::Axpy(acc2, tmpFp32[2u * head_dim], active_w[k + 2u], head_dim);
                AscendC::Axpy(acc3, tmpFp32[3u * head_dim], active_w[k + 3u], head_dim);
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (; k < n_nz; ++k) {
                AscendC::Cast(
                    tmpFp32[0], ubInBf16[active_ranks[k] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(acc0, tmpFp32[0], active_w[k], head_dim);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Add(acc0, acc0, acc1, head_dim);
            AscendC::Add(acc2, acc2, acc3, head_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(acc0, acc0, acc2, head_dim);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (n_nz > 0u) {
            AscendC::Cast(
                tmpFp32[0], ubInBf16[active_ranks[0u] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(acc0, tmpFp32[0], active_w[0u], head_dim);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t k = 1u; k < n_nz; ++k) {
                AscendC::Cast(
                    tmpFp32[0], ubInBf16[active_ranks[k] * aligned_cols], AscendC::RoundMode::CAST_NONE, head_dim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(acc0, tmpFp32[0], active_w[k], head_dim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate<float>(acc0, 0.0f, head_dim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
    AscendC::Cast(ubOutBf16, acc0, AscendC::RoundMode::CAST_RINT, head_dim);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);

    AscendC::DataCopy(outGm[(static_cast<uint64_t>(t) * num_heads + h) * head_dim], ubOutU16, head_dim);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
}

}  // namespace

extern "C" __global__ __aicore__ void dcp_lse_combine_bf16(
    __gm__ void* recv_ptr,
    __gm__ void* local_out_ptr,
    __gm__ void* local_lse_ptr,
    __gm__ void* local_mask_ptr,
    __gm__ void* out_ptr,
    uint32_t dcp_size,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint64_t recv_sr,
    uint64_t recv_sh,
    uint64_t recv_st,
    uint64_t loc_st,
    uint64_t loc_sh,
    uint64_t loc_lse_st,
    uint64_t loc_lse_sh,
    uint32_t has_local,
    uint32_t has_local_mask)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const uint32_t packed_dim = head_dim + 4u;
    const uint32_t aligned_cols = ((packed_dim + 15u) / 16u) * 16u;
    const uint32_t total_entries = dcp_size + (has_local ? 1u : 0u);
    constexpr uint32_t MAX_ENTRIES = 32u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf0, inBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf0, outBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf0, accBuf1, accBuf2, accBuf3, tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lseBuf, wBuf, maskVecBuf, redBuf, oneBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> locLseBuf0, locLseBuf1, locMaskBuf0, locMaskBuf1;

    pipe.InitBuffer(inBuf0, total_entries * aligned_cols * sizeof(uint16_t));
    pipe.InitBuffer(inBuf1, total_entries * aligned_cols * sizeof(uint16_t));
    pipe.InitBuffer(outBuf0, head_dim * sizeof(uint16_t));
    pipe.InitBuffer(outBuf1, head_dim * sizeof(uint16_t));
    pipe.InitBuffer(accBuf0, head_dim * sizeof(float));
    pipe.InitBuffer(accBuf1, head_dim * sizeof(float));
    pipe.InitBuffer(accBuf2, head_dim * sizeof(float));
    pipe.InitBuffer(accBuf3, head_dim * sizeof(float));
    pipe.InitBuffer(tmpBuf, 4u * head_dim * sizeof(float));
    pipe.InitBuffer(lseBuf, MAX_ENTRIES * sizeof(float));
    pipe.InitBuffer(wBuf, MAX_ENTRIES * sizeof(float));
    pipe.InitBuffer(maskVecBuf, MAX_ENTRIES * sizeof(float));
    pipe.InitBuffer(redBuf, 32u);
    pipe.InitBuffer(oneBuf, 32u);
    pipe.InitBuffer(locLseBuf0, 32u);
    pipe.InitBuffer(locLseBuf1, 32u);
    // Fixed 32B per-slot mask buffers keep UB usage independent of num_tokens.
    pipe.InitBuffer(locMaskBuf0, 32u);
    pipe.InitBuffer(locMaskBuf1, 32u);

    AscendC::GlobalTensor<uint16_t> recvGm, locOutGm, outGm;
    AscendC::GlobalTensor<uint32_t> locLseGmU32;
    AscendC::GlobalTensor<uint8_t> maskGm;
    recvGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(recv_ptr));
    if (has_local != 0u) {
        locOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(local_out_ptr));
        locLseGmU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(local_lse_ptr));
        if (has_local_mask != 0u) {
            maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(local_mask_ptr));
        }
    }
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out_ptr));

    AscendC::LocalTensor<uint16_t> ubInU16_0 = inBuf0.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> ubInU16_1 = inBuf1.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> ubInBf16_0 = inBuf0.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> ubInBf16_1 = inBuf1.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> ubOutBf16_0 = outBuf0.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> ubOutBf16_1 = outBuf1.Get<bfloat16_t>();
    AscendC::LocalTensor<uint16_t> ubOutU16_0 = outBuf0.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> ubOutU16_1 = outBuf1.Get<uint16_t>();
    AscendC::LocalTensor<float> acc0 = accBuf0.Get<float>();
    AscendC::LocalTensor<float> acc1 = accBuf1.Get<float>();
    AscendC::LocalTensor<float> acc2 = accBuf2.Get<float>();
    AscendC::LocalTensor<float> acc3 = accBuf3.Get<float>();
    AscendC::LocalTensor<float> tmpFp32 = tmpBuf.Get<float>();
    AscendC::LocalTensor<float> lseFp32 = lseBuf.Get<float>();
    AscendC::LocalTensor<float> wFp32 = wBuf.Get<float>();
    AscendC::LocalTensor<float> maskVecF = maskVecBuf.Get<float>();
    AscendC::LocalTensor<float> redFp32 = redBuf.Get<float>();
    AscendC::LocalTensor<float> oneFp32 = oneBuf.Get<float>();
    AscendC::LocalTensor<uint32_t> ubLocLseU32_0 = locLseBuf0.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> ubLocLseU32_1 = locLseBuf1.Get<uint32_t>();
    AscendC::LocalTensor<uint8_t> ubLocMask_0 = locMaskBuf0.Get<uint8_t>();
    AscendC::LocalTensor<uint8_t> ubLocMask_1 = locMaskBuf1.Get<uint8_t>();

    auto *in_u64_0 = reinterpret_cast<__ubuf__ uint64_t *>(ubInU16_0.GetPhyAddr());
    auto *in_u64_1 = reinterpret_cast<__ubuf__ uint64_t *>(ubInU16_1.GetPhyAddr());
    auto *loc_lse_0 = reinterpret_cast<__ubuf__ uint32_t *>(ubLocLseU32_0.GetPhyAddr());
    auto *loc_lse_1 = reinterpret_cast<__ubuf__ uint32_t *>(ubLocLseU32_1.GetPhyAddr());
    auto *loc_mask_0 = reinterpret_cast<__ubuf__ uint8_t *>(ubLocMask_0.GetPhyAddr());
    auto *loc_mask_1 = reinterpret_cast<__ubuf__ uint8_t *>(ubLocMask_1.GetPhyAddr());
    auto *lse_u64_p = reinterpret_cast<__ubuf__ uint64_t *>(lseFp32.GetPhyAddr());
    auto *msk_u64_p = reinterpret_cast<__ubuf__ uint64_t *>(maskVecF.GetPhyAddr());
    auto *w_u64_p = reinterpret_cast<__ubuf__ uint64_t *>(wFp32.GetPhyAddr());

    AscendC::Duplicate<float>(lseFp32, 0.0f, MAX_ENTRIES);
    AscendC::Duplicate<float>(maskVecF, 0.0f, MAX_ENTRIES);
    AscendC::Duplicate<float>(oneFp32, 1.0f, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

    const uint32_t total_rows = num_heads * num_tokens;
    const uint32_t block_idx = AscendC::GetBlockIdx();
    const uint32_t block_num = AscendC::GetBlockNum();
    const uint32_t rows_per_core = (total_rows + block_num - 1u) / block_num;
    const uint32_t row_start = block_idx * rows_per_core;
    const uint32_t row_end = (row_start + rows_per_core < total_rows) ? (row_start + rows_per_core) : total_rows;
    if (row_start >= row_end) {
        return;
    }

    const uint64_t rank_gap_u64 = (recv_sr - packed_dim) * sizeof(uint16_t);
    const bool single_burst = (rank_gap_u64 <= 0xFFFFFFFFull);
    const uint32_t rank_gap_bytes = static_cast<uint32_t>(rank_gap_u64);
    const uint32_t u64_stride = aligned_cols >> 2u;
    const uint32_t u64_head_off = head_dim >> 2u;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    IssueCombineCopyIn(
        ubInU16_0, ubLocLseU32_0, ubLocMask_0, recvGm, locOutGm, locLseGmU32, maskGm,
        row_start, num_tokens, dcp_size, head_dim, packed_dim, aligned_cols,
        recv_sr, recv_sh, recv_st, loc_st, loc_sh, loc_lse_st, loc_lse_sh,
        has_local, has_local_mask, single_burst, rank_gap_bytes, EVENT_ID0);

    for (uint32_t row = row_start; row < row_end; row += 2u) {
        if (row + 1u < row_end) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            IssueCombineCopyIn(
                ubInU16_1, ubLocLseU32_1, ubLocMask_1, recvGm, locOutGm, locLseGmU32, maskGm,
                row + 1u, num_tokens, dcp_size, head_dim, packed_dim, aligned_cols,
                recv_sr, recv_sh, recv_st, loc_st, loc_sh, loc_lse_st, loc_lse_sh,
                has_local, has_local_mask, single_burst, rank_gap_bytes, EVENT_ID1);
        }
        ProcessOneCombineRow(
            ubInBf16_0, ubOutBf16_0, ubOutU16_0, in_u64_0, loc_lse_0, loc_mask_0,
            lse_u64_p, msk_u64_p, w_u64_p, lseFp32, wFp32, maskVecF, redFp32, oneFp32,
            acc0, acc1, acc2, acc3, tmpFp32, outGm,
            row, num_tokens, num_heads, dcp_size, total_entries, head_dim, aligned_cols,
            u64_stride, u64_head_off, has_local, has_local_mask, EVENT_ID0);

        const uint32_t row1 = row + 1u;
        if (row1 < row_end) {
            if (row1 + 1u < row_end) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                IssueCombineCopyIn(
                    ubInU16_0, ubLocLseU32_0, ubLocMask_0, recvGm, locOutGm, locLseGmU32, maskGm,
                    row1 + 1u, num_tokens, dcp_size, head_dim, packed_dim, aligned_cols,
                    recv_sr, recv_sh, recv_st, loc_st, loc_sh, loc_lse_st, loc_lse_sh,
                    has_local, has_local_mask, single_burst, rank_gap_bytes, EVENT_ID0);
            }
            ProcessOneCombineRow(
                ubInBf16_1, ubOutBf16_1, ubOutU16_1, in_u64_1, loc_lse_1, loc_mask_1,
                lse_u64_p, msk_u64_p, w_u64_p, lseFp32, wFp32, maskVecF, redFp32, oneFp32,
                acc0, acc1, acc2, acc3, tmpFp32, outGm,
                row1, num_tokens, num_heads, dcp_size, total_entries, head_dim, aligned_cols,
                u64_stride, u64_head_off, has_local, has_local_mask, EVENT_ID1);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
}

namespace vllm_ascend {

void dcp_lse_combine_bf16_impl(
    void *stream,
    void *recv,
    void *local_out,
    void *local_lse,
    void *local_mask,
    void *out,
    uint32_t dcp_size,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint64_t recv_sr,
    uint64_t recv_sh,
    uint64_t recv_st,
    uint64_t loc_st,
    uint64_t loc_sh,
    uint64_t loc_lse_st,
    uint64_t loc_lse_sh,
    uint32_t has_local,
    uint32_t has_local_mask,
    uint32_t aiv_num)
{
    uint32_t total_rows = num_tokens * num_heads;
    uint32_t block_dim = (total_rows < aiv_num) ? total_rows : aiv_num;
    if (block_dim == 0u) {
        return;
    }
    dcp_lse_combine_bf16<<<block_dim, nullptr, stream>>>(
        recv,
        local_out,
        local_lse,
        local_mask,
        out,
        dcp_size,
        num_tokens,
        num_heads,
        head_dim,
        recv_sr,
        recv_sh,
        recv_st,
        loc_st,
        loc_sh,
        loc_lse_st,
        loc_lse_sh,
        has_local,
        has_local_mask);
}

}  // namespace vllm_ascend
