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

__aicore__ inline void IssueWToB1(
    const AscendC::LocalTensor<bfloat16_t> &b1,
    const AscendC::GlobalTensor<bfloat16_t> &wGm,
    uint32_t n_start,
    uint32_t n_cnt,
    uint32_t k0,
    uint32_t k_tile,
    uint32_t K,
    event_t ev)
{
    AscendC::Nd2NzParams nd2nz;
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(n_cnt);
    nd2nz.dValue = static_cast<uint16_t>(k_tile);
    nd2nz.srcNdMatrixStride = 0;
    nd2nz.srcDValue = static_cast<uint16_t>(K);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(n_cnt);
    nd2nz.dstNzNStride = 1;
    nd2nz.dstNzMatrixStride = 0;
    AscendC::DataCopy(b1, wGm[static_cast<uint64_t>(n_start) * K + k0], nd2nz);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev);
}

// Pure AIC Cube kernel body for tiny-M BF16 GEMV/GEMM (1 <= M <= 16, K % 256 == 0, N % 16 == 0).
// Streams raw ND weights directly into L0B Zn via Nd2Nz + LoadData(ifTranspose=false) and writes
// either FP32 (NoQuant) or BF16 (F322BF16) ND outputs directly from L0C via hardware Fixpipe.
template <typename OutT, QuantMode_t QuantMode>
__aicore__ inline void TinyMBf16GemvCubeBody(
    __gm__ void* x_ptr,
    __gm__ void* w_ptr,
    __gm__ void* y_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    constexpr uint32_t CUBE_M0 = 16u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_TILE_FRACS = K_TILE / 16u;
    constexpr uint32_t MAX_N_FRAGS_PER_TILE = 4u;  // 64 cols * 256 * 2B = 32KB per L0B slot (double-buffered = 64KB)

    const uint32_t block_idx = AscendC::GetBlockIdx();
    const uint32_t block_num = AscendC::GetBlockNum();

    const uint32_t total_n_frags = N / 16u;
    const uint32_t base_frags = total_n_frags / block_num;
    const uint32_t rem_frags = total_n_frags % block_num;
    const uint32_t my_frags = base_frags + ((block_idx < rem_frags) ? 1u : 0u);
    if (my_frags == 0u) {
        return;
    }
    const uint32_t start_frag = block_idx * base_frags + ((block_idx < rem_frags) ? block_idx : rem_frags);
    const uint32_t buf_frags = (my_frags < MAX_N_FRAGS_PER_TILE) ? my_frags : MAX_N_FRAGS_PER_TILE;
    const uint32_t buf_n = buf_frags * 16u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> a1Buf;
    AscendC::TBuf<AscendC::TPosition::B1> b1Buf0, b1Buf1;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf0, l0aBuf1;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf0, l0bBuf1;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf;

    pipe.InitBuffer(a1Buf, CUBE_M0 * K * sizeof(bfloat16_t));
    pipe.InitBuffer(b1Buf0, buf_n * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b1Buf1, buf_n * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(l0aBuf0, CUBE_M0 * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(l0aBuf1, CUBE_M0 * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(l0bBuf0, buf_n * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(l0bBuf1, buf_n * K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(l0cBuf, CUBE_M0 * buf_n * sizeof(float));

    AscendC::GlobalTensor<bfloat16_t> xGm, wGm;
    AscendC::GlobalTensor<OutT> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x_ptr));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w_ptr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutT *>(y_ptr));

    AscendC::LocalTensor<bfloat16_t> a1 = a1Buf.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> b1_0 = b1Buf0.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> b1_1 = b1Buf1.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> l0a_0 = l0aBuf0.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> l0a_1 = l0aBuf1.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> l0b_0 = l0bBuf0.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> l0b_1 = l0bBuf1.Get<bfloat16_t>();
    AscendC::LocalTensor<float> l0c = l0cBuf.Get<float>();

    // Avoid TPipe::Init() reserved M_MTE1 EVENT_ID0/1/2 on dav_c220.
    constexpr event_t EV_A_RDY = EVENT_ID2;
    constexpr event_t EV_B0 = EVENT_ID0;
    constexpr event_t EV_B1 = EVENT_ID1;
    constexpr event_t EV_M0 = EVENT_ID3;
    constexpr event_t EV_M1 = EVENT_ID4;
    constexpr event_t EV_FIX = EVENT_ID3;

    // 1. Load entire X [M, K] once into L1 (A1) as FRACTAL_NZ [K/16, 16, 16].
    AscendC::Nd2NzParams nd2nzA;
    nd2nzA.ndNum = 1;
    nd2nzA.nValue = static_cast<uint16_t>(M);
    nd2nzA.dValue = static_cast<uint16_t>(K);
    nd2nzA.srcNdMatrixStride = 0;
    nd2nzA.srcDValue = static_cast<uint16_t>(K);
    nd2nzA.dstNzC0Stride = static_cast<uint16_t>(CUBE_M0);
    nd2nzA.dstNzNStride = 1;
    nd2nzA.dstNzMatrixStride = 0;
    AscendC::DataCopy(a1, xGm, nd2nzA);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EV_A_RDY);

    const uint32_t k_steps = K / K_TILE;

    AscendC::LoadData2DParams ldA;
    ldA.startIndex = 0;
    ldA.repeatTimes = static_cast<uint8_t>(K_TILE_FRACS);
    ldA.srcStride = 1;
    ldA.dstGap = 0;
    ldA.ifTranspose = false;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_M0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_M1);

    for (uint32_t f_off = 0u; f_off < my_frags; f_off += MAX_N_FRAGS_PER_TILE) {
        const uint32_t cur_frags =
            (f_off + MAX_N_FRAGS_PER_TILE <= my_frags) ? MAX_N_FRAGS_PER_TILE : (my_frags - f_off);
        const uint32_t n_start = (start_frag + f_off) * 16u;
        const uint32_t n_cnt = cur_frags * 16u;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B0);
        IssueWToB1(b1_0, wGm, n_start, n_cnt, 0u, K_TILE, K, EV_B0);

        if (f_off == 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EV_A_RDY);
        }

        AscendC::LoadData2DParams ldB;
        ldB.startIndex = 0;
        ldB.repeatTimes = static_cast<uint8_t>(K_TILE_FRACS * cur_frags);
        ldB.srcStride = 1;
        ldB.dstGap = 0;
        ldB.ifTranspose = false;

        AscendC::MmadParams mmad;
        mmad.m = static_cast<uint16_t>(CUBE_M0);
        mmad.n = static_cast<uint16_t>(n_cnt);
        mmad.k = static_cast<uint16_t>(K_TILE);
        mmad.cmatrixSource = false;

        for (uint32_t step = 0u; step < k_steps; step += 2u) {
            if (step + 1u < k_steps) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B1);
                IssueWToB1(b1_1, wGm, n_start, n_cnt, (step + 1u) * K_TILE, K_TILE, K, EV_B1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EV_B0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_M0);
            AscendC::LoadData(l0a_0, a1[step * K_TILE * CUBE_M0], ldA);
            AscendC::LoadData(l0b_0, b1_0, ldB);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EV_B0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EV_B0);
            mmad.cmatrixInitVal = (step == 0u);
            AscendC::Mmad(l0c, l0a_0, l0b_0, mmad);
            // dav_c220 requires PIPE_M barrier when (mmadM/16)*(mmadN/16) < 10.
            AscendC::PipeBarrier<PIPE_M>();
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_M0);

            const uint32_t step1 = step + 1u;
            if (step1 < k_steps) {
                if (step1 + 1u < k_steps) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B0);
                    IssueWToB1(b1_0, wGm, n_start, n_cnt, (step1 + 1u) * K_TILE, K_TILE, K, EV_B0);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EV_B1);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_M1);
                AscendC::LoadData(l0a_1, a1[step1 * K_TILE * CUBE_M0], ldA);
                AscendC::LoadData(l0b_1, b1_1, ldB);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EV_B1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EV_B1);
                mmad.cmatrixInitVal = false;
                AscendC::Mmad(l0c, l0a_1, l0b_1, mmad);
                AscendC::PipeBarrier<PIPE_M>();
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_M1);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EV_FIX);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EV_FIX);

        AscendC::FixpipeParamsV220 fixParams(
            static_cast<uint16_t>(n_cnt),
            static_cast<uint16_t>(M),
            static_cast<uint16_t>(CUBE_M0),
            static_cast<uint32_t>(N),
            false);
        fixParams.quantPre = QuantMode;
        AscendC::Fixpipe<OutT, float, AscendC::CFG_ROW_MAJOR>(yGm[n_start], l0c, fixParams);

        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EV_FIX);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EV_FIX);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_B1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_M0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_M1);
}

}  // namespace

extern "C" __global__ __aicore__ void tiny_m_bf16_gemv_cube_bf16(
    __gm__ void* x_ptr,
    __gm__ void* w_ptr,
    __gm__ void* y_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TinyMBf16GemvCubeBody<bfloat16_t, QuantMode_t::F322BF16>(x_ptr, w_ptr, y_ptr, M, K, N);
}

extern "C" __global__ __aicore__ void tiny_m_bf16_gemv_cube_f32(
    __gm__ void* x_ptr,
    __gm__ void* w_ptr,
    __gm__ void* y_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TinyMBf16GemvCubeBody<float, QuantMode_t::NoQuant>(x_ptr, w_ptr, y_ptr, M, K, N);
}

namespace vllm_ascend {

void tiny_m_bf16_gemv_impl(
    void *stream,
    void *x,
    void *w,
    void *y,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t aic_num,
    bool out_fp32)
{
    if (M == 0u || K == 0u || N == 0u || aic_num == 0u) {
        return;
    }
    uint32_t n_frags = N / 16u;
    uint32_t block_dim = (n_frags < aic_num) ? n_frags : aic_num;
    if (block_dim == 0u) {
        return;
    }
    if (out_fp32) {
        tiny_m_bf16_gemv_cube_f32<<<block_dim, nullptr, stream>>>(x, w, y, M, K, N);
    } else {
        tiny_m_bf16_gemv_cube_bf16<<<block_dim, nullptr, stream>>>(x, w, y, M, K, N);
    }
}

}  // namespace vllm_ascend
