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

#include "gdn_recoverssm_common.h"
#include "types.h"

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

namespace {

constexpr int32_t kCubeDepth = 2;
constexpr float kCubeInvSqrt128 = 0x1.6a09e6p-4f;

// norm_mode: 0 = no fused norm, 1 = silu/swish, 2 = sigmoid.
class GdnRecoverSSMVerifyBf16CubeKernel {
public:
    __aicore__ inline GdnRecoverSSMVerifyBf16CubeKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR state_gm, GM_ADDR slots_gm, GM_ADDR packed_gm, GM_ADDR gate_gm,
        GM_ADDR yws_gm, GM_ADDR gws_gm, GM_ADDR v_gm, GM_ADDR replay_gm,
        GM_ADDR output_gm, GM_ADDR norm_z_gm, GM_ADDR norm_w_gm,
        int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,
        int32_t prefetch_state, int32_t norm_mode, int32_t norm_weight_fp32)
    {
        pages_ = pages;
        replay_stride_ = replay_stride;
        value_stride_ = value_stride;
        norm_eps_ = norm_eps;
        prefetch_state_ = (prefetch_state != 0);
        norm_mode_ = norm_mode;
        norm_weight_fp32_ = (norm_weight_fp32 != 0);

        state_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        packed_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed_gm));
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_gm));
        yws_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yws_gm));
        gws_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gws_gm));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_gm));
        replay_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(replay_gm));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_gm));
        norm_z_raw_ = reinterpret_cast<__gm__ bfloat16_t*>(norm_z_gm);
        norm_w_raw_ = norm_w_gm;

        if ASCEND_IS_AIC {
            constexpr uint32_t kStateL1Bytes = 2u * 384u * 128u * sizeof(bfloat16_t);
            constexpr uint32_t kQkL1Bytes = 16u * 128u * sizeof(bfloat16_t);
            pipe_.InitBuffer(l1_buf_, kStateL1Bytes + kQkL1Bytes);
            pipe_.InitBuffer(l0a_buf_, 16u * 128u * sizeof(bfloat16_t));
            pipe_.InitBuffer(l0b_buf_, 32u * 384u * sizeof(bfloat16_t));
            pipe_.InitBuffer(l0c_buf_, (16u * 384u + 16u * 16u) * sizeof(float));
        }
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(ub_, 160u * 1024u);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            ProcessCube();
        }
        if ASCEND_IS_AIV {
            ProcessVec();
        }
    }

private:
    __aicore__ inline void LoadStateToL1(AscendC::LocalTensor<bfloat16_t>& dst, int64_t start_row)
    {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = 384;
        params.dValue = 128;
        params.srcNdMatrixStride = 0;
        params.srcDValue = 128;
        params.dstNzC0Stride = 384;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        AscendC::DataCopy(dst, state_[start_row * 128], params);
    }

    __aicore__ inline void LoadQkToL1(AscendC::LocalTensor<bfloat16_t>& dst, int64_t job)
    {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = 8;
        params.dValue = 128;
        params.srcNdMatrixStride = 0;
        params.srcDValue = 128;
        params.dstNzC0Stride = 16;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        AscendC::DataCopy(dst, packed_[job * 1024], params);
    }

    __aicore__ inline void ProcessCube()
    {
        using namespace AscendC;

        constexpr int32_t kStateBuffers = 2;
        constexpr uint32_t kStateElems = 384u * 128u;
        auto state_l1 = l1_buf_.GetWithOffset<bfloat16_t>(kStateBuffers * kStateElems, 0);
        auto qk_l1 = l1_buf_.GetWithOffset<bfloat16_t>(16 * 128, kStateBuffers * kStateElems * sizeof(bfloat16_t));
        auto l0a = l0a_buf_.GetWithOffset<bfloat16_t>(16 * 128, 0);
        auto l0b = l0b_buf_.GetWithOffset<bfloat16_t>(32 * 384, 0);
        auto proj_l0c = l0c_buf_.GetWithOffset<float>(16 * 384, 0);
        auto gram_l0c = l0c_buf_.GetWithOffset<float>(16 * 16, 16 * 384 * sizeof(float));

        const int32_t core = GetBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * 8;
        const int32_t active_waves = (active_jobs + 23) / 24;

        if (active_jobs > 0) {
            InitConstValue(qk_l1, {1, 8, 0, static_cast<bfloat16_t>(0.0f)});
            PipeBarrier<PIPE_MTE2>();
        }

        const int32_t core_row = core / 8;
        const int32_t core_head = core % 8;
        const int32_t head_start = core_head * 384;
        if (prefetch_state_ && core < active_jobs) {
            const int32_t raw = slots_.GetValue((1 + core_row) * 4);
            const int32_t base = slots_.GetValue((1 + core_row) * 4 + 1);
            if (raw > 0 && raw < pages_) {
                auto dst = state_l1[0];
                LoadStateToL1(dst, static_cast<int64_t>(base) + head_start);
            }
        }

        for (int32_t wave = 0; wave < active_waves; ++wave) {
            const int32_t job = wave * 24 + core;
            if (job >= active_jobs) {
                continue;
            }
            const int32_t row = job / 8;
            const int32_t raw = slots_.GetValue((1 + row) * 4);
            const bool active = (raw > 0 && raw < pages_);
            const int32_t cur_slot = prefetch_state_ ? (wave & 1) : 0;

            if (active) {
                if (!prefetch_state_) {
                    const int32_t base = slots_.GetValue((1 + row) * 4 + 1);
                    auto dst = state_l1[0];
                    LoadStateToL1(dst, static_cast<int64_t>(base) + (job % 8) * 384);
                }
                LoadQkToL1(qk_l1, job);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

            if (prefetch_state_ && job + 24 < active_jobs) {
                const int32_t next_row = row + 3;
                const int32_t next_raw = slots_.GetValue((1 + next_row) * 4);
                const int32_t next_base = slots_.GetValue((1 + next_row) * 4 + 1);
                if (next_raw > 0 && next_raw < pages_) {
                    auto next_dst = state_l1[((wave + 1) & 1) * kStateElems];
                    LoadStateToL1(next_dst, static_cast<int64_t>(next_base) + (job % 8) * 384);
                }
            }

            if (active) {
                // GEMM 1: proj_l0c [16, 384] = qk_l1 [16, 128] @ state_l1 [384, 128]^T, kStep = 32.
                const auto ld_a2 = gdn_recoverssm::MakeLoad2D(2);
                const auto ld_b24 = gdn_recoverssm::MakeLoad2D(24);
                for (int32_t kb = 0; kb < 8; kb += 2) {
                    LoadData(l0a[0], qk_l1[kb * 256], ld_a2);
                    LoadData(l0b[0], state_l1[cur_slot * kStateElems + kb * 384 * 16], ld_b24);
                    PipeBarrier<PIPE_MTE1>();
                    LoadData(l0b[24 * 256], state_l1[cur_slot * kStateElems + (kb + 1) * 384 * 16], ld_b24);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    MmadParams mm;
                    mm.m = 16;
                    mm.n = 384;
                    mm.k = 32;
                    mm.cmatrixInitVal = (kb == 0);
                    Mmad(proj_l0c, l0a, l0b, mm);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                }

                // GEMM 2: gram_l0c [16, 16] = qk_l1 [16, 128] @ qk_l1 [16, 128]^T, kStep = 128.
                const auto ld_g8 = gdn_recoverssm::MakeLoad2D(8);
                LoadData(l0a[0], qk_l1[0], ld_g8);
                LoadData(l0b[0], qk_l1[0], ld_g8);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                MmadParams mm_g;
                mm_g.m = 16;
                mm_g.n = 16;
                mm_g.k = 128;
                mm_g.cmatrixInitVal = true;
                Mmad(gram_l0c, l0a, l0b, mm_g);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_FIX>(EVENT_ID5);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
            }

            if (wave >= kCubeDepth) {
                CrossCoreWaitFlag(6);
            }
            if (active) {
                const int32_t ws = core * kCubeDepth + (wave % kCubeDepth);
                FixpipeParamsV220 fp_proj;
                fp_proj.nSize = 384;
                fp_proj.mSize = 16;
                fp_proj.srcStride = 16;
                fp_proj.dstStride = 384;
                fp_proj.ndNum = 1;
                fp_proj.quantPre = QuantMode_t::NoQuant;
                Fixpipe(yws_[static_cast<int64_t>(ws) * 6144], proj_l0c, fp_proj);

                FixpipeParamsV220 fp_gram;
                fp_gram.nSize = 16;
                fp_gram.mSize = 16;
                fp_gram.srcStride = 16;
                fp_gram.dstStride = 16;
                fp_gram.ndNum = 1;
                fp_gram.quantPre = QuantMode_t::NoQuant;
                Fixpipe(gws_[static_cast<int64_t>(ws) * 256], gram_l0c, fp_gram);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(5);
            PipeBarrier<PIPE_ALL>();
        }

        for (int32_t tail = 0; tail < kCubeDepth; ++tail) {
            if (core + 24 * tail < active_jobs) {
                CrossCoreWaitFlag(6);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> AllocUb(uint32_t count, uint32_t& off)
    {
        auto t = ub_.GetWithOffset<T>(count, off);
        off = (off + count * static_cast<uint32_t>(sizeof(T)) + 31u) & ~31u;
        return t;
    }

    __aicore__ inline void ProcessVec()
    {
        using namespace AscendC;

        uint32_t off = 0;
        auto proj = AllocUb<float>(8 * 256, off);
        auto gram = AllocUb<float>(256, off);
        auto gates = AllocUb<float>(48, off);
        auto keys = AllocUb<bfloat16_t>(512, off);
        auto values_bf16 = AllocUb<bfloat16_t>(4 * 256, off);
        auto values = AllocUb<float>(4 * 256, off);
        auto pred = AllocUb<float>(128, off);
        auto result = AllocUb<float>(128, off);
        auto outputs = AllocUb<bfloat16_t>(4 * 256, off);
        auto records = AllocUb<float>(2 * 4 * 264, off);

        LocalTensor<bfloat16_t> norm_z, norm_weight_bf;
        LocalTensor<float> norm_weight_fp, norm_x, norm_gate, norm_exp, norm_square, norm_reductions,
            norm_rstd_values, norm_rstd_blocks, reduce_tmp;
        LocalTensor<uint32_t> norm_rstd_offsets;

        GlobalTensor<bfloat16_t> norm_z_gm;
        GlobalTensor<bfloat16_t> norm_w_bf_gm;
        GlobalTensor<float> norm_w_fp_gm;

        if (norm_mode_ != 0) {
            norm_z = AllocUb<bfloat16_t>(4 * 256, off);
            norm_weight_bf = AllocUb<bfloat16_t>(128, off);
            norm_weight_fp = AllocUb<float>(128, off);
            norm_x = AllocUb<float>(4 * 256, off);
            norm_gate = AllocUb<float>(4 * 256, off);
            norm_exp = AllocUb<float>(4 * 256, off);
            norm_square = AllocUb<float>(4 * 256, off);
            norm_reductions = AllocUb<float>(64, off);
            norm_rstd_offsets = AllocUb<uint32_t>(8, off);
            norm_rstd_values = AllocUb<float>(8, off);
            norm_rstd_blocks = AllocUb<float>(64, off);
            reduce_tmp = AllocUb<float>(128, off);

            norm_z_gm.SetGlobalBuffer(norm_z_raw_);
            if (norm_weight_fp32_) {
                norm_w_fp_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_raw_));
                DataCopyPad(norm_weight_fp, norm_w_fp_gm[0], DataCopyExtParams{1, 128 * sizeof(float), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
            } else {
                norm_w_bf_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_raw_));
                DataCopyPad(norm_weight_bf, norm_w_bf_gm[0], DataCopyExtParams{1, 128 * sizeof(bfloat16_t), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                Cast(norm_weight_fp, norm_weight_bf, RoundMode::CAST_NONE, 128);
            }
            for (int32_t i = 0; i < 8; ++i) {
                norm_rstd_offsets.SetValue(i, static_cast<uint32_t>(i * 32));
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }

        const int32_t group = GetBlockIdx() / 2;
        const int32_t sid = GetSubBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * 8;

        for (int32_t wave = 0, job = group; job < active_jobs; ++wave, job += 24) {
            const int32_t part = sid ^ (wave & 1);
            const int32_t first = part * 2;
            const int32_t owned = 2 - part;
            const int32_t width = owned * 128;
            const int32_t row = job / 8;
            const int32_t head = (job % 8) * 3 + first;
            const int32_t m_off = (1 + row) * 4;
            const int32_t page = slots_.GetValue(m_off);
            const int32_t begin = slots_.GetValue(m_off + 2);
            const int32_t end = slots_.GetValue(m_off + 3);
            const int32_t count = end - begin;
            const bool active = (page > 0 && page < pages_);

            if (active) {
                DataCopyPad(
                    gates,
                    gate_[static_cast<int64_t>(job) * 48],
                    DataCopyExtParams{1, 48 * sizeof(float), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                DataCopyPad(
                    keys,
                    packed_[static_cast<int64_t>(job) * 1024],
                    DataCopyExtParams{1, static_cast<uint32_t>(count * 128 * sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    values_bf16,
                    v_[static_cast<int64_t>(begin) * value_stride_ + head * 128],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((value_stride_ - width) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }

            CrossCoreWaitFlag(5);
            if (active) {
                const int32_t ws = group * kCubeDepth + (wave % kCubeDepth);
                DataCopyPad(
                    proj,
                    yws_[static_cast<int64_t>(ws) * 6144 + first * 128],
                    DataCopyExtParams{
                        8,
                        static_cast<uint32_t>(width * sizeof(float)),
                        static_cast<uint32_t>((384 - width) * sizeof(float)),
                        0,
                        0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                DataCopyPad(
                    gram,
                    gws_[static_cast<int64_t>(ws) * 256],
                    DataCopyExtParams{1, 256 * sizeof(float), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            CrossCoreSetFlag<2, PIPE_MTE2>(6);

            if (active) {
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Cast(values, values_bf16, RoundMode::CAST_NONE, count * width);

                float kn[4], qn[4];
                for (int32_t t = 0; t < count; ++t) {
                    kn[t] = gates.GetValue(32 + t);
                    qn[t] = gates.GetValue(36 + t);
                }
                for (int32_t h = 0; h < owned; ++h) {
                    const int32_t lane = first + h;
                    float decay[4], beta[4];
                    for (int32_t t = 0; t < count; ++t) {
                        decay[t] = gates.GetValue(t * 4 + lane);
                        beta[t] = gates.GetValue(16 + t * 4 + lane);
                        records.SetValue(h * 1056 + t * 264 + 256, decay[t]);
                    }
                    SetFlag<HardEvent::S_V>(0);
                    WaitFlag<HardEvent::S_V>(0);

                    float prefix = 1.0f;
                    for (int32_t t = 0; t < count; ++t) {
                        prefix *= decay[t];
                        Muls(pred, proj[t * width + h * 128], prefix * kn[t], 128);
                        Muls(result, proj[(t + 4) * width + h * 128], prefix * qn[t], 128);
                        PipeBarrier<PIPE_V>();
                        for (int32_t j = 0; j < t; ++j) {
                            float weight = 1.0f;
                            for (int32_t k = j + 1; k <= t; ++k) {
                                weight *= decay[k];
                            }
                            auto previous = records[h * 1056 + j * 264];
                            Axpy(pred, previous, weight * gram.GetValue(j * 16 + t) * kn[j] * kn[t], 128);
                            Axpy(result, previous, weight * gram.GetValue(j * 16 + t + 4) * kn[j] * qn[t], 128);
                            PipeBarrier<PIPE_V>();
                        }
                        auto c = records[h * 1056 + t * 264];
                        Sub(c, values[t * width + h * 128], pred, 128);
                        PipeBarrier<PIPE_V>();
                        Muls(c, c, beta[t], 128);
                        PipeBarrier<PIPE_V>();
                        Axpy(result, c, gram.GetValue(t * 16 + t + 4) * kn[t] * qn[t], 128);
                        PipeBarrier<PIPE_V>();
                        Muls(result, result, kCubeInvSqrt128, 128);
                        PipeBarrier<PIPE_V>();
                        Cast(outputs[t * width + h * 128], result, RoundMode::CAST_RINT, 128);
                        Cast(c[128], keys[t * 128], RoundMode::CAST_NONE, 128);
                        PipeBarrier<PIPE_V>();
                        Muls(c[128], c[128], kn[t], 128);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_ALL>();
                if (count == 4) {
                    DataCopyPad(
                        replay_[static_cast<int64_t>(page) * replay_stride_ + head * 1028],
                        records,
                        DataCopyExtParams{static_cast<uint16_t>(owned * 4), 257 * sizeof(float), 0, 0, 0});
                } else {
                    for (int32_t h = 0; h < owned; ++h) {
                        DataCopyPad(
                            replay_[static_cast<int64_t>(page) * replay_stride_ + (head + h) * 1028],
                            records[h * 1056],
                            DataCopyExtParams{static_cast<uint16_t>(count), 257 * sizeof(float), 0, 0, 0});
                    }
                }
            } else {
                Duplicate(outputs, static_cast<bfloat16_t>(0.0f), count * width);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
            }

            if (norm_mode_ != 0) {
                DataCopyPad(
                    norm_z,
                    norm_z_gm[static_cast<int64_t>(begin) * 3072 + head * 128],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((3072 - width) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);

                const int32_t norm_elements = count * width;
                Cast(norm_x, outputs, RoundMode::CAST_NONE, norm_elements);
                Cast(norm_gate, norm_z, RoundMode::CAST_NONE, norm_elements);
                PipeBarrier<PIPE_V>();
                Mul(norm_square, norm_x, norm_x, norm_elements);
                Muls(norm_exp, norm_gate, -1.0f, norm_elements);
                PipeBarrier<PIPE_V>();
                Exp(norm_exp, norm_exp, norm_elements);
                PipeBarrier<PIPE_V>();
                Adds(norm_exp, norm_exp, 1.0f, norm_elements);
                PipeBarrier<PIPE_V>();
                if (norm_mode_ == 2) {
                    Duplicate(norm_gate, 1.0f, norm_elements);
                    PipeBarrier<PIPE_V>();
                }
                Div(norm_gate, norm_gate, norm_exp, norm_elements);
                PipeBarrier<PIPE_V>();

                const int32_t norm_rows = count * owned;
                Duplicate(norm_reductions, 0.0f, 64);
                PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < norm_rows; ++i) {
                    ReduceSum(norm_reductions[i * 8], norm_square[i * 128], reduce_tmp, 128);
                    PipeBarrier<PIPE_V>();
                }
                Muls(norm_reductions, norm_reductions, 1.0f / 128.0f, 64);
                PipeBarrier<PIPE_V>();
                Adds(norm_reductions, norm_reductions, norm_eps_, 64);
                PipeBarrier<PIPE_V>();
                Rsqrt(norm_reductions, norm_reductions, 64);
                PipeBarrier<PIPE_V>();
                Gather(norm_rstd_values, norm_reductions, norm_rstd_offsets, uint32_t(0), 8);
                PipeBarrier<PIPE_V>();
                Brcb(norm_rstd_blocks, norm_rstd_values, 1, BrcbRepeatParams(1, 8));
                PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < norm_rows; ++i) {
                    const int32_t r = i * 128;
                    Mul(norm_exp[r], norm_x[r], norm_rstd_blocks[i * 8], 64, 2, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                    PipeBarrier<PIPE_V>();
                    Mul(norm_x[r], norm_exp[r], norm_weight_fp, 128);
                    PipeBarrier<PIPE_V>();
                }
                Mul(norm_x, norm_x, norm_gate, norm_elements);
                PipeBarrier<PIPE_V>();
                Cast(outputs, norm_x, RoundMode::CAST_RINT, norm_elements);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
            }

            DataCopyPad(
                output_[static_cast<int64_t>(begin * 24 + head) * 128],
                outputs,
                DataCopyExtParams{
                    static_cast<uint16_t>(count),
                    static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((3072 - width) * sizeof(bfloat16_t)),
                    0});
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;

    AscendC::GlobalTensor<bfloat16_t> state_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<bfloat16_t> packed_;
    AscendC::GlobalTensor<float> gate_;
    AscendC::GlobalTensor<float> yws_;
    AscendC::GlobalTensor<float> gws_;
    AscendC::GlobalTensor<bfloat16_t> v_;
    AscendC::GlobalTensor<float> replay_;
    AscendC::GlobalTensor<bfloat16_t> output_;
    __gm__ bfloat16_t* norm_z_raw_{nullptr};
    GM_ADDR norm_w_raw_{nullptr};

    int32_t pages_{0}, value_stride_{0}, norm_mode_{0};
    int64_t replay_stride_{0};
    float norm_eps_{1e-6f};
    bool prefetch_state_{false}, norm_weight_fp32_{false};
};

}  // namespace

extern "C" __global__ __aicore__ void gdn_recoverssm_verify_bf16_cube_kernel(
    GM_ADDR state, GM_ADDR slots, GM_ADDR packed, GM_ADDR gate,
    GM_ADDR yws, GM_ADDR gws, GM_ADDR v, GM_ADDR replay,
    GM_ADDR output, GM_ADDR norm_z, GM_ADDR norm_w,
    int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,
    int32_t prefetch_state, int32_t norm_mode, int32_t norm_weight_fp32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GdnRecoverSSMVerifyBf16CubeKernel op;
    op.Init(state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,
            pages, replay_stride, value_stride, norm_eps, prefetch_state, norm_mode, norm_weight_fp32);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_verify_bf16_cube_impl(
    void* stream, void* state, void* slots, void* packed, void* gate,
    void* yws, void* gws, void* v, void* replay, void* output, void* norm_z, void* norm_w,
    int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,
    bool prefetch_state, int32_t norm_mode, bool norm_weight_fp32)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    gdn_recoverssm_verify_bf16_cube_kernel<<<24u, nullptr, stream>>>(
        state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,
        pages, replay_stride, value_stride, norm_eps,
        prefetch_state ? 1 : 0, norm_mode, norm_weight_fp32 ? 1 : 0);
#endif
}

}  // namespace vllm_ascend
