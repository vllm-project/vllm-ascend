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

// Bit-exact RMSNorm epilogue: consumes the fp32 per-row variance produced by
// the PyTorch native chain and reproduces its rsqrt/scale/cast rounding with
// a captured 2^23-entry rsqrt table. The variance is deliberately NOT computed
// here: on Ascend A3 the native fp32 reduction and this kernel's LUT path must
// share exactly the same fp32 input to produce bit-identical bf16 outputs.

#include <cstdint>
#include "kernel_operator.h"

namespace {
constexpr int32_t SUPPORTED_HIDDEN = 5120;
constexpr int32_t MAX_BLOCKS = 24;
}  // namespace

extern "C" __global__ __aicore__ void bit_exact_rmsnorm_kernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR mean_in, GM_ADDR te, GM_ADDR to,
    int32_t rows, int32_t hidden, float eps, int32_t num_blocks)
{
    if (rows <= 0 || hidden != SUPPORTED_HIDDEN || num_blocks <= 0 ||
        num_blocks > MAX_BLOCKS) {
        return;
    }
    const int32_t block_idx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t rows_per_block = (rows + num_blocks - 1) / num_blocks;
    int64_t start_row = static_cast<int64_t>(block_idx) * rows_per_block;
    int64_t end_row = start_row + rows_per_block;
    if (end_row > rows) end_row = rows;
    if (start_row >= end_row) return;

    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> x_gm, w_gm, y_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x),
                         static_cast<uint64_t>(rows) * SUPPORTED_HIDDEN);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight), SUPPORTED_HIDDEN);
    y_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y),
                         static_cast<uint64_t>(rows) * SUPPORTED_HIDDEN);
    AscendC::GlobalTensor<float> mean_gm;
    mean_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mean_in), rows);
    AscendC::GlobalTensor<uint32_t> te_gm, to_gm;
    te_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(te), 1u << 23);
    to_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(to), 1u << 23);

    const uint32_t bf16_bytes = SUPPORTED_HIDDEN * sizeof(bfloat16_t);
    const uint32_t f32_bytes = SUPPORTED_HIDDEN * sizeof(float);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> x_queue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> w_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> y_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> x_f32_buf, w_f32_buf, inv_buf;
    pipe.InitBuffer(x_queue, 1, bf16_bytes);
    pipe.InitBuffer(w_queue, 1, bf16_bytes);
    pipe.InitBuffer(y_queue, 1, bf16_bytes);
    pipe.InitBuffer(x_f32_buf, f32_bytes);
    pipe.InitBuffer(w_f32_buf, f32_bytes);
    pipe.InitBuffer(inv_buf, f32_bytes);

    AscendC::DataCopyExtParams copy_params{1, bf16_bytes, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> pad_params{false, 0, 0, 0};

    AscendC::LocalTensor<bfloat16_t> w_local = w_queue.AllocTensor<bfloat16_t>();
    AscendC::DataCopyPad(w_local, w_gm, copy_params, pad_params);
    w_queue.EnQue(w_local);
    w_local = w_queue.DeQue<bfloat16_t>();
    AscendC::LocalTensor<float> w_f32 = w_f32_buf.Get<float>();
    AscendC::Cast(w_f32, w_local, AscendC::RoundMode::CAST_NONE, SUPPORTED_HIDDEN);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::LocalTensor<float> x_f32 = x_f32_buf.Get<float>();
    AscendC::LocalTensor<float> inv_vec = inv_buf.Get<float>();

    for (int64_t row = start_row; row < end_row; ++row) {
        const uint64_t base = static_cast<uint64_t>(row) * SUPPORTED_HIDDEN;
        AscendC::LocalTensor<bfloat16_t> x_cur = x_queue.AllocTensor<bfloat16_t>();
        AscendC::DataCopyPad(x_cur, x_gm[base], copy_params, pad_params);
        x_queue.EnQue(x_cur);
        x_cur = x_queue.DeQue<bfloat16_t>();
        AscendC::Cast(x_f32, x_cur, AscendC::RoundMode::CAST_NONE, SUPPORTED_HIDDEN);
        x_queue.FreeTensor(x_cur);
        AscendC::PipeBarrier<PIPE_V>();

        const float var = mean_gm.GetValue(static_cast<uint64_t>(row));
        const float biased = var + eps;
        const uint32_t vb = *reinterpret_cast<const uint32_t*>(&biased);
        const int32_t exponent = static_cast<int32_t>((vb >> 23) & 0xFFu) - 127;
        const uint32_t mantissa = vb & 0x7FFFFFu;
        const uint32_t table_bits = (exponent & 1)
            ? to_gm.GetValue(mantissa) : te_gm.GetValue(mantissa);
        const int32_t shift = exponent >> 1;
        const uint32_t inv_bits =
            table_bits - static_cast<uint32_t>(static_cast<int64_t>(shift) * (1LL << 23));
        const float inv = *reinterpret_cast<const float*>(&inv_bits);

        AscendC::Duplicate(inv_vec, inv, SUPPORTED_HIDDEN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(x_f32, x_f32, inv_vec, SUPPORTED_HIDDEN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(x_f32, x_f32, w_f32, SUPPORTED_HIDDEN);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<bfloat16_t> y_local = y_queue.AllocTensor<bfloat16_t>();
        AscendC::Cast(y_local, x_f32, AscendC::RoundMode::CAST_RINT, SUPPORTED_HIDDEN);
        AscendC::PipeBarrier<PIPE_V>();
        y_queue.EnQue(y_local);
        y_local = y_queue.DeQue<bfloat16_t>();
        AscendC::DataCopyPad(y_gm[base], y_local, copy_params);
        y_queue.FreeTensor(y_local);
    }
    w_queue.FreeTensor(w_local);
}

namespace vllm_ascend {
extern void bitexact_rmsnorm_impl(
    void* x, void* weight, void* y, void* mean_in, void* te, void* to,
    int32_t rows, int32_t hidden, float eps, int32_t num_blocks, void* stream)
{
    bit_exact_rmsnorm_kernel<<<num_blocks, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(x)),
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(weight)),
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(y)),
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(mean_in)),
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(te)),
        reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(to)),
        rows, hidden, eps, num_blocks);
}
}  // namespace vllm_ascend
