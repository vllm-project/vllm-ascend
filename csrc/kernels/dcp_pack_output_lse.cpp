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

__aicore__ inline uint16_t U8ToBf16Exact(uint32_t v)
{
    if (v == 0u) {
        return 0u;
    }
    uint32_t lz = static_cast<uint32_t>(__builtin_clz(v));
    uint32_t exp = 158u - lz;
    uint32_t mant = ((v << (lz + 1u)) >> 25u) & 0x7Fu;
    return static_cast<uint16_t>((exp << 7u) | mant);
}

// Encodes an IEEE-754 FP32 bit pattern into the 4-BF16 wire format used by
// pack_dcp_output_lse, packed into a single uint64_t for a 1-instruction UB store.
__aicore__ inline uint64_t EncodeLseBitsToBf16x4(uint32_t bits)
{
    uint32_t exp_u = (bits >> 23u) & 0xFFu;
    if (exp_u >= 255u) {
        return 0ull;
    }
    uint32_t frac = bits & 0x7FFFFFu;
    uint32_t sig = frac | ((exp_u == 0u) ? 0u : 0x800000u);
    uint16_t f0;
    if ((bits & 0x7FFFFFFFu) == 0u) {
        f0 = 0x4300u;
    } else {
        uint32_t c_int = ((exp_u > 1u) ? exp_u : 1u) + 1u;
        f0 = U8ToBf16Exact(c_int);
        if ((bits >> 31u) != 0u) {
            f0 |= 0x8000u;
        }
    }
    uint64_t f1 = U8ToBf16Exact((sig >> 16u) & 0xFFu);
    uint64_t f2 = U8ToBf16Exact((sig >> 8u) & 0xFFu);
    uint64_t f3 = U8ToBf16Exact(sig & 0xFFu);
    return static_cast<uint64_t>(f0) | (f1 << 16u) | (f2 << 32u) | (f3 << 48u);
}

}  // namespace

extern "C" __global__ __aicore__ void dcp_pack_output_lse_bf16(
    __gm__ void* partial_output_ptr,
    __gm__ void* lse_ptr,
    __gm__ void* sum_ptr,
    __gm__ void* mask_ptr,
    __gm__ void* send_ptr,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint64_t out_st,
    uint64_t out_sh,
    uint64_t lse_st,
    uint64_t lse_sh,
    uint64_t sum_st,
    uint64_t sum_sh,
    uint32_t from_stats,
    uint32_t has_mask,
    uint32_t chunk_t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t MAX_CHUNK_T = 16u;
    const uint32_t packed_dim = head_dim + 4u;
    const uint32_t aligned_cols = ((packed_dim + 15u) / 16u) * 16u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf0, rowBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lseBuf0, lseBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf0, sumBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf0, maskBuf1;
    pipe.InitBuffer(rowBuf0, MAX_CHUNK_T * aligned_cols * sizeof(uint16_t));
    pipe.InitBuffer(rowBuf1, MAX_CHUNK_T * aligned_cols * sizeof(uint16_t));
    pipe.InitBuffer(lseBuf0, MAX_CHUNK_T * 32u);
    pipe.InitBuffer(lseBuf1, MAX_CHUNK_T * 32u);
    pipe.InitBuffer(sumBuf0, MAX_CHUNK_T * 32u);
    pipe.InitBuffer(sumBuf1, MAX_CHUNK_T * 32u);
    // Fixed 32B per-chunk mask buffers keep UB usage independent of num_tokens.
    pipe.InitBuffer(maskBuf0, 32u);
    pipe.InitBuffer(maskBuf1, 32u);

    AscendC::GlobalTensor<uint16_t> outGm, sendGm;
    AscendC::GlobalTensor<uint32_t> lseGmU32;
    AscendC::GlobalTensor<float> sumGmF;
    AscendC::GlobalTensor<uint8_t> maskGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(partial_output_ptr));
    lseGmU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(lse_ptr));
    sumGmF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sum_ptr));
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask_ptr));
    sendGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(send_ptr));

    AscendC::LocalTensor<uint16_t> ubRows[2] = {rowBuf0.Get<uint16_t>(), rowBuf1.Get<uint16_t>()};
    AscendC::LocalTensor<uint32_t> ubLseU32[2] = {lseBuf0.Get<uint32_t>(), lseBuf1.Get<uint32_t>()};
    AscendC::LocalTensor<float> ubLseF[2] = {lseBuf0.Get<float>(), lseBuf1.Get<float>()};
    AscendC::LocalTensor<float> ubSumF[2] = {sumBuf0.Get<float>(), sumBuf1.Get<float>()};
    AscendC::LocalTensor<uint8_t> ubMask[2] = {maskBuf0.Get<uint8_t>(), maskBuf1.Get<uint8_t>()};

    __ubuf__ uint64_t *row_u64_ptr[2] = {
        reinterpret_cast<__ubuf__ uint64_t *>(ubRows[0].GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint64_t *>(ubRows[1].GetPhyAddr()),
    };
    __ubuf__ uint32_t *lse_u32_ptr[2] = {
        reinterpret_cast<__ubuf__ uint32_t *>(ubLseU32[0].GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t *>(ubLseU32[1].GetPhyAddr()),
    };
    __ubuf__ uint8_t *mask_u8_ptr[2] = {
        reinterpret_cast<__ubuf__ uint8_t *>(ubMask[0].GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint8_t *>(ubMask[1].GetPhyAddr()),
    };

    const uint32_t t_tiles = (num_tokens + chunk_t - 1u) / chunk_t;
    const uint32_t total_tiles = num_heads * t_tiles;
    const uint32_t block_idx = AscendC::GetBlockIdx();
    const uint32_t block_num = AscendC::GetBlockNum();

    const bool out_strided_burst = (out_st >= head_dim) && (((out_st - head_dim) * sizeof(uint16_t)) <= 0xFFFFFFFFull);
    const uint32_t out_gap_bytes =
        out_strided_burst ? static_cast<uint32_t>((out_st - head_dim) * sizeof(uint16_t)) : 0u;
    const uint32_t out_ub_gap_blk = ((aligned_cols - head_dim) * sizeof(uint16_t)) / 32u;

    const bool tight_stats = (from_stats != 0u) ? (lse_st == 1u && sum_st == 1u) : (lse_st == 1u);
    const bool lse_strided_burst = (lse_st >= 1u) && (((lse_st - 1u) * sizeof(uint32_t)) <= 0xFFFFFFFFull);
    const uint32_t lse_gap_bytes =
        lse_strided_burst ? static_cast<uint32_t>((lse_st - 1u) * sizeof(uint32_t)) : 0u;
    const bool sum_strided_burst = (sum_st >= 1u) && (((sum_st - 1u) * sizeof(float)) <= 0xFFFFFFFFull);
    const uint32_t sum_gap_bytes = sum_strided_burst ? static_cast<uint32_t>((sum_st - 1u) * sizeof(float)) : 0u;

    const uint32_t u64_stride = aligned_cols >> 2u;
    const uint32_t u64_head_off = head_dim >> 2u;

    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t iter = 0u;
    for (uint32_t tile = block_idx; tile < total_tiles; tile += block_num, ++iter) {
        const uint32_t slot = iter & 1u;
        const event_t ev = (slot == 0u) ? EVENT_ID0 : EVENT_ID1;

        const uint32_t h = tile / t_tiles;
        const uint32_t t0 = (tile % t_tiles) * chunk_t;
        const uint32_t cnt = (t0 + chunk_t <= num_tokens) ? chunk_t : (num_tokens - t0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);

        uint32_t zero_mask = 0u;
        if (has_mask != 0u) {
            AscendC::DataCopyExtParams mp{1, cnt, 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint8_t> mpad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubMask[slot], maskGm[t0], mp, mpad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            for (uint32_t c = 0u; c < cnt; ++c) {
                if (mask_u8_ptr[slot][c] != 0u) {
                    zero_mask |= (1u << c);
                }
            }
        }

        if (out_strided_burst && zero_mask == 0u) {
            AscendC::DataCopyExtParams op{
                static_cast<uint16_t>(cnt),
                static_cast<uint32_t>(head_dim * sizeof(uint16_t)),
                out_gap_bytes,
                out_ub_gap_blk,
                0,
            };
            AscendC::DataCopyPadExtParams<uint16_t> opad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubRows[slot], outGm[t0 * out_st + h * out_sh], op, opad);
        } else {
            AscendC::DataCopyExtParams op1{1, static_cast<uint32_t>(head_dim * sizeof(uint16_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint16_t> opad1{false, 0, 0, 0};
            for (uint32_t c = 0u; c < cnt; ++c) {
                if ((zero_mask & (1u << c)) == 0u) {
                    AscendC::DataCopyPad(
                        ubRows[slot][c * aligned_cols], outGm[(t0 + c) * out_st + h * out_sh], op1, opad1);
                }
            }
        }

        const uint32_t lse_ub_step = tight_stats ? 1u : 8u;
        if (tight_stats) {
            AscendC::DataCopyExtParams lp{1, static_cast<uint32_t>(cnt * sizeof(uint32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint32_t> lpad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubLseU32[slot], lseGmU32[t0 * lse_st + h * lse_sh], lp, lpad);
        } else if (lse_strided_burst) {
            AscendC::DataCopyExtParams lp{
                static_cast<uint16_t>(cnt), static_cast<uint32_t>(sizeof(uint32_t)), lse_gap_bytes, 0, 0};
            AscendC::DataCopyPadExtParams<uint32_t> lpad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubLseU32[slot], lseGmU32[t0 * lse_st + h * lse_sh], lp, lpad);
        } else {
            for (uint32_t c = 0u; c < cnt; ++c) {
                AscendC::DataCopyExtParams lp{1, static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<uint32_t> lpad{false, 0, 0, 0};
                AscendC::DataCopyPad(ubLseU32[slot][c * 8u], lseGmU32[(t0 + c) * lse_st + h * lse_sh], lp, lpad);
            }
        }

        if (from_stats != 0u) {
            if (tight_stats) {
                const uint8_t right_pad = static_cast<uint8_t>(((cnt + 7u) & ~7u) - cnt);
                AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> spad{right_pad != 0u, 0, right_pad, 1.0f};
                AscendC::DataCopyPad(ubSumF[slot], sumGmF[t0 * sum_st + h * sum_sh], sp, spad);
            } else if (sum_strided_burst) {
                AscendC::DataCopyExtParams sp{
                    static_cast<uint16_t>(cnt), static_cast<uint32_t>(sizeof(float)), sum_gap_bytes, 0, 0};
                AscendC::DataCopyPadExtParams<float> spad{true, 0, 7, 1.0f};
                AscendC::DataCopyPad(ubSumF[slot], sumGmF[t0 * sum_st + h * sum_sh], sp, spad);
            } else {
                for (uint32_t c = 0u; c < cnt; ++c) {
                    AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> spad{true, 0, 7, 1.0f};
                    AscendC::DataCopyPad(ubSumF[slot][c * 8u], sumGmF[(t0 + c) * sum_st + h * sum_sh], sp, spad);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
            const uint32_t n_stat = tight_stats ? ((cnt + 7u) & ~7u) : (cnt * 8u);
            AscendC::Ln(ubSumF[slot], ubSumF[slot], n_stat);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubLseF[slot], ubLseF[slot], ubSumF[slot], n_stat);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(ev);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev);
        }

        if (zero_mask != 0u) {
            if (from_stats == 0u) {
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            }
            for (uint32_t c = 0u; c < cnt; ++c) {
                if ((zero_mask & (1u << c)) != 0u) {
                    AscendC::Duplicate<uint16_t>(ubRows[slot][c * aligned_cols], static_cast<uint16_t>(0), head_dim);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
        }

        for (uint32_t c = 0u; c < cnt; ++c) {
            uint32_t lse_bits =
                ((zero_mask & (1u << c)) != 0u) ? 0xFF800000u : lse_u32_ptr[slot][c * lse_ub_step];
            row_u64_ptr[slot][c * u64_stride + u64_head_off] = EncodeLseBitsToBf16x4(lse_bits);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev);
        if (zero_mask != 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        }

        AscendC::DataCopyExtParams copyOut{
            static_cast<uint16_t>(cnt),
            static_cast<uint32_t>(packed_dim * sizeof(uint16_t)),
            0,
            0,
            0,
        };
        const uint64_t dst_offset = (static_cast<uint64_t>(h) * num_tokens + t0) * packed_dim;
        AscendC::DataCopyPad(sendGm[dst_offset], ubRows[slot], copyOut);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

namespace vllm_ascend {

void dcp_pack_output_lse_bf16_impl(
    void *stream,
    void *partial_output,
    void *lse,
    void *sum,
    void *mask,
    void *send,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint64_t out_st,
    uint64_t out_sh,
    uint64_t lse_st,
    uint64_t lse_sh,
    uint64_t sum_st,
    uint64_t sum_sh,
    uint32_t from_stats,
    uint32_t has_mask,
    uint32_t aiv_num)
{
    if (num_tokens == 0u || num_heads == 0u || aiv_num == 0u) {
        return;
    }
    uint32_t chunk_t = 16u;
    if (num_heads * ((num_tokens + 15u) / 16u) < aiv_num) {
        chunk_t = 8u;
        if (num_heads * ((num_tokens + 7u) / 8u) < aiv_num) {
            chunk_t = 4u;
            if (num_heads * ((num_tokens + 3u) / 4u) < aiv_num) {
                chunk_t = 2u;
                if (num_heads * ((num_tokens + 1u) / 2u) < aiv_num) {
                    chunk_t = 1u;
                }
            }
        }
    }
    uint32_t total_tiles = num_heads * ((num_tokens + chunk_t - 1u) / chunk_t);
    uint32_t block_dim = (total_tiles < aiv_num) ? total_tiles : aiv_num;
    if (block_dim == 0u) {
        return;
    }
    dcp_pack_output_lse_bf16<<<block_dim, nullptr, stream>>>(
        partial_output,
        lse,
        sum,
        mask,
        send,
        num_tokens,
        num_heads,
        head_dim,
        out_st,
        out_sh,
        lse_st,
        lse_sh,
        sum_st,
        sum_sh,
        from_stats,
        has_mask,
        chunk_t);
}

}  // namespace vllm_ascend
