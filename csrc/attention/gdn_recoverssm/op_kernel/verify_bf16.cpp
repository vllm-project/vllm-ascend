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

#include "common.h"

namespace {
using namespace gdn_recoverssm;
__aicore__ inline void InverseNorm(AscendC::LocalTensor<float> sums, AscendC::LocalTensor<float> ones,
                                  float eps, uint32_t size)
{
    using namespace AscendC;
    Adds(sums, sums, eps, size);
    PipeBarrier<PIPE_V>();
    Sqrt(sums, sums, size);
    Duplicate(ones, 1.0f, size);
    PipeBarrier<PIPE_V>();
    Div(sums, ones, sums, size);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline AscendC::LoadData2DParams MakeLoad2D(uint8_t repeat_times)
{
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = repeat_times;
    p.srcStride = 1;
    p.sid = 0;
    p.dstGap = 0;
    p.ifTranspose = false;
    return p;
}

constexpr int32_t kCubeTile = 16;
constexpr int32_t kCubeTileElems = kCubeTile * kCubeTile;
constexpr int32_t kHeadTiles = kHeadDim / kCubeTile;
constexpr int32_t kProjectionTiles = 2;  // Load two adjacent K tiles per projection Mmad.
constexpr int32_t kProjectionK = kProjectionTiles * kCubeTile;
constexpr int32_t kCubeDepth = 2;
constexpr int32_t kInputsReady = 3;
constexpr int32_t kPackDone = 4;
constexpr int32_t kProjectionReady = 5;
constexpr int32_t kProjectionConsumed = 6;
constexpr float kQueryScale = 0.08838834764831845f;  // 1 / sqrt(kHeadDim), with kHeadDim = 128.

class VerifyInputPreparation {
    static constexpr int32_t kAbStride = gdn_recoverssm::kBlockBytes / sizeof(bfloat16_t);
    static constexpr int32_t kAbPlane = gdn_recoverssm::kMaxWindow * kAbStride;
    struct UbLayout {
        alignas(gdn_recoverssm::kBlockBytes) bfloat16_t qk_bf[gdn_recoverssm::kPackedElems];
        alignas(gdn_recoverssm::kBlockBytes) float qk_fp[gdn_recoverssm::kPackedElems];
        alignas(gdn_recoverssm::kBlockBytes) float reduce_tmp[gdn_recoverssm::kHeadDim];
        alignas(gdn_recoverssm::kBlockBytes) bfloat16_t ab_bf[2 * kAbPlane];
        alignas(kBlockBytes) float ab_fp[2 * kAbPlane], x_vec[kGateGroup];
        alignas(kBlockBytes) float neg_alog[kGateGroup], bias_vec[kGateGroup];
        alignas(kBlockBytes) uint32_t ab_offsets[kGateGroup], head_offsets[kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float gates_ub[gdn_recoverssm::kGateElems], alog_ub[kMaxValueHeads];
        alignas(gdn_recoverssm::kBlockBytes) float bias_ub[kMaxValueHeads];
    };
public:
    __aicore__ inline void Init(
        AscendC::TPipe& pipe_, GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR a_gm, GM_ADDR b_gm,
        GM_ADDR alog_gm, GM_ADDR bias_gm, GM_ADDR meta_gm, GM_ADDR packed_gm, GM_ADDR gates_gm,
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
        int32_t num_k_heads, int32_t v_heads_per_k)
    {
        q_stride_ = q_stride;
        k_stride_ = k_stride;
        a_stride_ = a_stride;
        b_stride_ = b_stride;
        num_k_heads_ = num_k_heads;
        v_heads_per_k_ = v_heads_per_k;
        num_v_heads_ = num_k_heads * v_heads_per_k;
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
        alog_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog_gm));
        bias_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        packed_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed_gm));
        gates_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gates_gm));

        pipe_.InitBuffer(ub_, sizeof(UbLayout));
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        using namespace gdn_recoverssm;
        auto qk_bf = GDN_UB_VIEW(ub_, UbLayout, qk_bf);
        auto qk_fp = GDN_UB_VIEW(ub_, UbLayout, qk_fp);
        auto reduce_tmp = GDN_UB_VIEW(ub_, UbLayout, reduce_tmp);
        auto ab_bf = GDN_UB_VIEW(ub_, UbLayout, ab_bf);
        auto ab_fp = GDN_UB_VIEW(ub_, UbLayout, ab_fp);
        auto ab_offsets = GDN_UB_VIEW(ub_, UbLayout, ab_offsets);
        auto head_offsets = GDN_UB_VIEW(ub_, UbLayout, head_offsets);
        auto neg_alog = GDN_UB_VIEW(ub_, UbLayout, neg_alog);
        auto bias_vec = GDN_UB_VIEW(ub_, UbLayout, bias_vec);
        auto x_vec = GDN_UB_VIEW(ub_, UbLayout, x_vec);
        auto gates_ub = GDN_UB_VIEW(ub_, UbLayout, gates_ub);
        auto alog_ub = GDN_UB_VIEW(ub_, UbLayout, alog_ub);
        auto bias_ub = GDN_UB_VIEW(ub_, UbLayout, bias_ub);

        // Both vector cores pack alternating waves for the same Cube core.
        const int32_t vid = GetBlockIdx() / 2 + GetSubBlockIdx() * kCubeCores;
        const int32_t block_num = kVectorCores;
        const int32_t total_jobs = meta_.GetValue(0) * num_k_heads_;

        if (vid >= total_jobs) {
            return;
        }
        LoadRows(alog_ub, alog_f32_, num_v_heads_);
        LoadRows(bias_ub, bias_f32_, num_v_heads_);
        // Gather uses byte offsets. Unused lanes alias the first valid value head.
        for (int32_t i = 0; i < kGateGroup; ++i) {
            const int32_t lane = i % kPaddedGateLanes;
            const int32_t h = lane < v_heads_per_k_ ? lane : 0;
            ab_offsets.SetValue(i, (i / kPaddedGateLanes * kAbStride + h) * sizeof(float));
            head_offsets.SetValue(i, h * sizeof(float));
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
        Muls(alog_ub, alog_ub, -1.0f, num_v_heads_);
        PipeBarrier<PIPE_V>();

        auto beta = gates_ub[kBetaOffset];
        auto qk_norm = gates_ub[kKeyNormOffset];
        for (int32_t job = vid; job < total_jobs; job += block_num) {
            const int32_t compact_row = job / num_k_heads_;
            const int32_t head = job % num_k_heads_;
            const int32_t m_off = (1 + compact_row) * gdn_recoverssm::kMetaWidth;
            const int32_t begin = meta_.GetValue(m_off + 2);
            const int32_t end = meta_.GetValue(m_off + 3);
            const int32_t count = end - begin;

            Duplicate(qk_bf, static_cast<bfloat16_t>(0.0f), kPackedElems);
            Duplicate(ab_bf, static_cast<bfloat16_t>(0.0f), 2 * kAbPlane);
            PipeBarrier<PIPE_V>();
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_MTE2>();

            LoadHead(qk_bf, k_, begin, head, count, k_stride_);
            LoadHead(qk_bf[kPackedElems / 2], q_, begin, head, count, q_stride_);
            LoadRows(ab_bf, a_[static_cast<int64_t>(begin) * a_stride_ + head * v_heads_per_k_],
                     v_heads_per_k_, count, a_stride_ - v_heads_per_k_);
            LoadRows(ab_bf[kAbPlane], b_[static_cast<int64_t>(begin) * b_stride_ + head * v_heads_per_k_],
                     v_heads_per_k_, count, b_stride_ - v_heads_per_k_);
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_MTE3>();
            DataCopyPad(
                packed_[static_cast<int64_t>(job) * kPackedElems],
                qk_bf,
                DataCopyExtParams{1, kPackedElems * sizeof(bfloat16_t), 0, 0, 0});

            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
            Cast(qk_fp, qk_bf, RoundMode::CAST_NONE, kPackedElems);
            Cast(ab_fp, ab_bf, RoundMode::CAST_NONE, 2 * kAbPlane);
            PipeBarrier<PIPE_V>();
            Mul(qk_fp, qk_fp, qk_fp, kPackedElems);
            PipeBarrier<PIPE_V>();
            for (int32_t p = 0; p < kPackedRows; ++p) {
                ReduceSum(qk_norm[p], qk_fp[p * kHeadDim], reduce_tmp, kHeadDim);
                PipeBarrier<PIPE_V>();
            }
            InverseNorm(qk_norm, reduce_tmp, 1e-6f, kPackedRows);

            const uint32_t head_offset = head * v_heads_per_k_ * sizeof(float);
            Gather(x_vec, ab_fp, ab_offsets, 0, kGateGroup);
            Gather(beta, ab_fp, ab_offsets, kAbPlane * sizeof(float), kGateGroup);
            Gather(neg_alog, alog_ub, head_offsets, head_offset, kGateGroup);
            Gather(bias_vec, bias_ub, head_offsets, head_offset, kGateGroup);
            PipeBarrier<PIPE_V>();
            Add(x_vec, x_vec, bias_vec, kGateGroup);
            Muls(beta, beta, -1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();

            // Softplus and sigmoid share exp(x) + 1 across adjacent gate planes.
            Mins(gates_ub, x_vec, 20.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Exp(gates_ub, gates_ub, 2 * kGateGroup);
            PipeBarrier<PIPE_V>();
            Adds(gates_ub, gates_ub, 1.0f, 2 * kGateGroup);
            PipeBarrier<PIPE_V>();
            Ln(gates_ub, gates_ub, kGateGroup);
            Duplicate(reduce_tmp, 1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Max(gates_ub, gates_ub, x_vec, kGateGroup);
            Div(beta, reduce_tmp, beta, kGateGroup);
            PipeBarrier<PIPE_V>();
            Mul(gates_ub, gates_ub, neg_alog, kGateGroup);
            PipeBarrier<PIPE_V>();
            Exp(gates_ub, gates_ub, kGateGroup);
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_MTE3>();
            DataCopyPad(
                gates_[static_cast<int64_t>(job) * kGateElems],
                gates_ub,
                DataCopyExtParams{1, kGateElems * sizeof(float), 0, 0, 0});
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE3_V>();
        }
    }

private:
    __aicore__ inline void LoadHead(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src,
                                    int32_t begin, int32_t head, int32_t count, int32_t stride)
    {
        using gdn_recoverssm::kHeadDim;
        gdn_recoverssm::LoadRows(dst, src[static_cast<int64_t>(begin) * stride + head * kHeadDim],
                                 kHeadDim, count, stride - kHeadDim);
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<bfloat16_t> q_, k_, a_, b_, packed_;
    AscendC::GlobalTensor<float> alog_f32_, bias_f32_, gates_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t q_stride_{0}, k_stride_{0}, a_stride_{0}, b_stride_{0};
    int32_t num_k_heads_{}, v_heads_per_k_{}, num_v_heads_{};
};

// norm_mode: 0 = no fused norm, 1 = silu/swish, 2 = sigmoid.
template <int32_t kValueHeadsPerKey>
class GdnRecoverSSMVerifyBf16CubeKernel {
    static constexpr int32_t kMaxHeadsPerAiv = (kValueHeadsPerKey + 1) / 2;
    static constexpr int32_t kExtraHead = kValueHeadsPerKey & 1;
    static constexpr int32_t kValueElems = kMaxWindow * kMaxHeadsPerAiv * kHeadDim;
    // Brcb reads a full block of row reductions even when only four rows are used.
    static_assert(kMaxWindow * kMaxHeadsPerAiv <= kFloatsPerBlock);

    struct UbLayout {
        alignas(kBlockBytes) float proj[2 * kValueElems], gram[kCubeTileElems], gates[kGateElems];
        alignas(kBlockBytes) bfloat16_t keys[kMaxWindow * kHeadDim], values_bf16[kValueElems];
        alignas(kBlockBytes) float values[kValueElems];
        alignas(kBlockBytes) bfloat16_t outputs[kValueElems];
        alignas(kBlockBytes) float records[kMaxHeadsPerAiv * kHeadUbPitch];
        alignas(kBlockBytes) bfloat16_t norm_z[kValueElems], norm_weight_bf[kHeadDim];
        alignas(kBlockBytes) float norm_weight_fp[kHeadDim], norm_x[kValueElems], norm_gate[kValueElems];
        alignas(kBlockBytes) float norm_exp[kValueElems], norm_square[kValueElems], norm_reductions[kFloatsPerBlock];
        alignas(kBlockBytes) float norm_rstd_blocks[kFloatsPerBlock * kFloatsPerBlock];
        alignas(kBlockBytes) float reduce_tmp[kHeadDim];
    };
public:
    static constexpr int32_t kStateN = kValueHeadsPerKey * kHeadDim;
    static constexpr int32_t kStateNBlocks = kStateN / kCubeTile;
    static constexpr uint32_t kStateElems = static_cast<uint32_t>(kStateN) * kHeadDim;
    static constexpr int64_t kProjWsElems = kCubeTile * kStateN;

    __aicore__ inline GdnRecoverSSMVerifyBf16CubeKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR state_gm, GM_ADDR slots_gm, GM_ADDR packed_gm, GM_ADDR gate_gm,
        GM_ADDR yws_gm, GM_ADDR gws_gm, GM_ADDR v_gm, GM_ADDR replay_gm,
        GM_ADDR output_gm, GM_ADDR norm_z_gm, GM_ADDR norm_w_gm,
        int32_t pages, int64_t replay_page_stride, int32_t replay_head_stride, int32_t value_stride,
        float norm_eps, int32_t num_k_heads, int32_t prefetch_state, int32_t norm_mode, int32_t norm_weight_fp32)
    {
        pages_ = pages;
        replay_page_stride_ = replay_page_stride;
        replay_head_stride_ = replay_head_stride;
        value_stride_ = value_stride;
        norm_eps_ = norm_eps;
        num_k_heads_ = num_k_heads;
        out_row_stride_ = num_k_heads * kStateN;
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
            constexpr uint32_t kStateL1Bytes = kCubeDepth * kStateElems * sizeof(bfloat16_t);
            constexpr uint32_t kQkL1Bytes = kCubeTile * kHeadDim * sizeof(bfloat16_t);
            pipe_.InitBuffer(l1_buf_, kStateL1Bytes + kQkL1Bytes);
            pipe_.InitBuffer(l0a_buf_, kQkL1Bytes);
            pipe_.InitBuffer(l0b_buf_, kProjectionK * static_cast<uint32_t>(kStateN) * sizeof(bfloat16_t));
            pipe_.InitBuffer(l0c_buf_, (kCubeTile * static_cast<uint32_t>(kStateN) + kCubeTileElems) * sizeof(float));
        }
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(ub_, norm_mode_ ? sizeof(UbLayout) : offsetof(UbLayout, norm_z));
        }
    }

    __aicore__ inline void Pack(GM_ADDR q, GM_ADDR k, GM_ADDR a, GM_ADDR b, GM_ADDR alog, GM_ADDR bias,
        GM_ADDR slots, GM_ADDR packed, GM_ADDR gate,
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride)
    {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            VerifyInputPreparation pack;
            pack.Init(pipe_, q, k, a, b, alog, bias, slots, packed, gate,
                      q_stride, k_stride, a_stride, b_stride, num_k_heads_, kValueHeadsPerKey);
            pack.Process();
            // Both vector cores must signal, even when one has no jobs.
            CrossCoreSetFlag<2, PIPE_MTE3>(kPackDone);
            CrossCoreWaitFlag(kInputsReady);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(kPackDone);
            CrossCoreSetFlag<2, PIPE_FIX>(kInputsReady);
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
    __aicore__ inline void LoadToL1(AscendC::LocalTensor<bfloat16_t>& dst,
                                    const AscendC::GlobalTensor<bfloat16_t>& src,
                                    uint16_t rows, uint16_t c0_stride)
    {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = kHeadDim;
        params.srcNdMatrixStride = 0;
        params.srcDValue = kHeadDim;
        params.dstNzC0Stride = c0_stride;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        AscendC::DataCopy(dst, src, params);
    }

    __aicore__ inline void ProcessCube()
    {
        using namespace AscendC;

        auto state_l1 = l1_buf_.GetWithOffset<bfloat16_t>(kCubeDepth * kStateElems, 0);
        auto qk_l1 = l1_buf_.GetWithOffset<bfloat16_t>(kCubeTile * kHeadDim,
            kCubeDepth * kStateElems * sizeof(bfloat16_t));
        auto l0a = l0a_buf_.GetWithOffset<bfloat16_t>(kCubeTile * kHeadDim, 0);
        auto l0b = l0b_buf_.GetWithOffset<bfloat16_t>(kProjectionK * kStateN, 0);
        auto proj_l0c = l0c_buf_.GetWithOffset<float>(kCubeTile * kStateN, 0);
        auto gram_l0c = l0c_buf_.GetWithOffset<float>(kCubeTileElems, kCubeTile * kStateN * sizeof(float));

        const int32_t core = GetBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * num_k_heads_;

        if (active_jobs > 0) {
            InitConstValue(qk_l1, {1, kHeadTiles, 0, static_cast<bfloat16_t>(0.0f)});
            PipeBarrier<PIPE_MTE2>();
        }

        const int32_t core_row = core / num_k_heads_;
        const int32_t core_head = core % num_k_heads_;
        const int32_t head_start = core_head * kStateN;
        if (prefetch_state_ && core < active_jobs) {
            const int32_t raw = slots_.GetValue((1 + core_row) * kMetaWidth);
            const int32_t base = slots_.GetValue((1 + core_row) * kMetaWidth + 1);
            if (raw > 0 && raw < pages_) {
                auto dst = state_l1[0];
                LoadToL1(dst, state_[(static_cast<int64_t>(base) + head_start) * kHeadDim], kStateN, kStateN);
            }
        }

        for (int32_t wave = 0, job = core; job < active_jobs; ++wave, job += kCubeCores) {
            const int32_t row = job / num_k_heads_;
            const int32_t raw = slots_.GetValue((1 + row) * kMetaWidth);
            const bool active = (raw > 0 && raw < pages_);
            const int32_t cur_slot = prefetch_state_ ? (wave & 1) : 0;

            if (active) {
                if (!prefetch_state_) {
                    const int32_t base = slots_.GetValue((1 + row) * kMetaWidth + 1);
                    auto dst = state_l1[0];
                    LoadToL1(dst,
                        state_[(static_cast<int64_t>(base) + (job % num_k_heads_) * kStateN) * kHeadDim],
                        kStateN, kStateN);
                }
                LoadToL1(qk_l1, packed_[job * gdn_recoverssm::kPackedElems], kPackedRows, kCubeTile);
            }
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_MTE1>();

            if (prefetch_state_ && job + kCubeCores < active_jobs) {
                const int32_t next_job = job + kCubeCores;
                const int32_t next_row = next_job / num_k_heads_;
                const int32_t next_head = next_job % num_k_heads_;
                const int32_t next_raw = slots_.GetValue((1 + next_row) * kMetaWidth);
                const int32_t next_base = slots_.GetValue((1 + next_row) * kMetaWidth + 1);
                if (next_raw > 0 && next_raw < pages_) {
                    auto next_dst = state_l1[((wave + 1) & 1) * kStateElems];
                    LoadToL1(next_dst,
                        state_[(static_cast<int64_t>(next_base) + next_head * kStateN) * kHeadDim], kStateN, kStateN);
                }
            }

            if (active) {
                // GEMM 1: proj_l0c [16, kStateN] = qk_l1 [16, 128] @ state_l1 [kStateN, 128]^T, kStep = 32.
                const auto ld_projection = MakeLoad2D(kProjectionTiles);
                const auto ld_b = MakeLoad2D(kStateNBlocks);
                for (int32_t kb = 0; kb < kHeadTiles; kb += kProjectionTiles) {
                    LoadData(l0a[0], qk_l1[kb * kCubeTileElems], ld_projection);
                    LoadData(l0b[0], state_l1[cur_slot * kStateElems + kb * kStateN * kCubeTile], ld_b);
                    PipeBarrier<PIPE_MTE1>();
                    LoadData(l0b[kStateNBlocks * kCubeTileElems],
                        state_l1[cur_slot * kStateElems + (kb + 1) * kStateN * kCubeTile], ld_b);
                    vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE1_M>();
                    MmadParams mm;
                    mm.m = kCubeTile;
                    mm.n = kStateN;
                    mm.k = kProjectionK;
                    mm.cmatrixInitVal = (kb == 0);
                    Mmad(proj_l0c, l0a, l0b, mm);
                    vllm_ascend::SetWaitFlag<AscendC::HardEvent::M_MTE1>();
                }

                // GEMM 2: gram_l0c [16, 16] = qk_l1 [16, 128] @ qk_l1 [16, 128]^T, kStep = 128.
                const auto ld_gram = MakeLoad2D(kHeadTiles);
                LoadData(l0a[0], qk_l1[0], ld_gram);
                LoadData(l0b[0], qk_l1[0], ld_gram);
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE1_M>();
                MmadParams mm_g;
                mm_g.m = kCubeTile;
                mm_g.n = kCubeTile;
                mm_g.k = kHeadDim;
                mm_g.cmatrixInitVal = true;
                Mmad(gram_l0c, l0a, l0b, mm_g);
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::M_MTE1>();
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::M_FIX>();
            }

            if (wave >= kCubeDepth) {
                CrossCoreWaitFlag(kProjectionConsumed);
            }
            if (active) {
                const int32_t ws = core * kCubeDepth + (wave % kCubeDepth);
                FixpipeParamsV220 fp;
                fp.nSize = kStateN;
                fp.mSize = kCubeTile;
                fp.srcStride = kCubeTile;
                fp.dstStride = kStateN;
                fp.ndNum = 1;
                fp.quantPre = QuantMode_t::NoQuant;
                Fixpipe(yws_[static_cast<int64_t>(ws) * kProjWsElems], proj_l0c, fp);

                fp.nSize = kCubeTile;
                fp.dstStride = kCubeTile;
                Fixpipe(gws_[static_cast<int64_t>(ws) * kCubeTileElems], gram_l0c, fp);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(kProjectionReady);
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::FIX_M>();
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE1_MTE2>();
        }

        for (int32_t tail = 0; tail < kCubeDepth; ++tail) {
            if (core + kCubeCores * tail < active_jobs) {
                CrossCoreWaitFlag(kProjectionConsumed);
            }
        }
    }

    __aicore__ inline void ComputeUpdates(int32_t first, int32_t owned, int32_t count)
    {
        using namespace AscendC;
        auto proj = GDN_UB_VIEW(ub_, UbLayout, proj);
        auto gram = GDN_UB_VIEW(ub_, UbLayout, gram);
        auto gates = GDN_UB_VIEW(ub_, UbLayout, gates);
        auto keys = GDN_UB_VIEW(ub_, UbLayout, keys);
        auto values_bf16 = GDN_UB_VIEW(ub_, UbLayout, values_bf16);
        auto values = GDN_UB_VIEW(ub_, UbLayout, values);
        auto outputs = GDN_UB_VIEW(ub_, UbLayout, outputs);
        auto records = GDN_UB_VIEW(ub_, UbLayout, records);

        const int32_t width = owned * kHeadDim;
        Cast(values, values_bf16, RoundMode::CAST_NONE, count * width);

        float kn[kMaxWindow], qn[kMaxWindow];
        for (int32_t t = 0; t < count; ++t) {
            kn[t] = gates.GetValue(kKeyNormOffset + t);
            qn[t] = gates.GetValue(kQueryNormOffset + t);
        }
        for (int32_t h = 0; h < owned; ++h) {
            const int32_t lane = first + h;
            float decay[kMaxWindow], beta[kMaxWindow];
            // Scale the checkpoint projections in place. The first four rows
            // predict values from keys, the next four accumulate query outputs.
            auto pred = proj[h * kHeadDim];
            auto result = proj[kMaxWindow * width + h * kHeadDim];
            auto updates = records[h * kHeadUbPitch];
            float prefix = 1.0f;
            for (int32_t t = 0; t < count; ++t) {
                decay[t] = gates.GetValue(t * kPaddedGateLanes + lane);
                beta[t] = gates.GetValue(kBetaOffset + t * kPaddedGateLanes + lane);
                records.SetValue(h * kHeadUbPitch + t * kRecordUbPitch + kDecayOffset, decay[t]);
                prefix *= decay[t];
                Muls(pred[t * width], pred[t * width], prefix * kn[t], kHeadDim);
                Muls(result[t * width], result[t * width], prefix * qn[t], kHeadDim);
                Cast(updates[t * kRecordUbPitch + kHeadDim], keys[t * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
            }
            PipeBarrier<PIPE_V>();

            vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();

            // Forward substitution. Each correction updates independent future
            // rows in parallel, preserving the accumulation order within each row.
            for (int32_t j = 0; j < count; ++j) {
                auto c = updates[j * kRecordUbPitch];
                const int32_t offset = j * width + h * kHeadDim;
                Sub(c, values[offset], pred[j * width], kHeadDim);
                Muls(c[kHeadDim], c[kHeadDim], kn[j], kHeadDim);
                PipeBarrier<PIPE_V>();
                Muls(c, c, beta[j], kHeadDim);
                PipeBarrier<PIPE_V>();
                auto output = result[j * width];
                const int32_t row_start = j * kCubeTile;
                Axpy(output, c, gram.GetValue(row_start + j + kMaxWindow) * kn[j] * qn[j], kHeadDim);
                float weight = 1.0f;
                for (int32_t t = j + 1; t < count; ++t) {
                    weight *= decay[t];
                    Axpy(pred[t * width], c, weight * gram.GetValue(row_start + t) * kn[j] * kn[t], kHeadDim);
                    Axpy(result[t * width], c,
                         weight * gram.GetValue(row_start + t + kMaxWindow) * kn[j] * qn[t], kHeadDim);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        auto results = proj[kMaxWindow * width];
        Muls(results, results, kQueryScale, count * width);
        PipeBarrier<PIPE_V>();
        Cast(outputs, results, RoundMode::CAST_RINT, count * width);
    }

    __aicore__ inline void StoreReplay(int32_t page, int32_t head, int32_t owned, int32_t count)
    {
        using namespace AscendC;
        auto records = GDN_UB_VIEW(ub_, UbLayout, records);
        const bool contiguous = count == kMaxWindow && replay_head_stride_ == kMaxWindow * kRecordGmPitch;
        const uint16_t rows = contiguous ? owned * count : count;
        const int64_t base = static_cast<int64_t>(page) * replay_page_stride_ + head * replay_head_stride_;
        for (int32_t h = 0; h < (contiguous ? 1 : owned); ++h) {
            DataCopyPad(replay_[base + h * replay_head_stride_], records[h * kHeadUbPitch],
                        DataCopyExtParams{rows, kRecordGmPitch * sizeof(float), 0, 0, 0});
        }
    }

    __aicore__ inline void LoadNormWeight()
    {
        using namespace AscendC;
        auto weight = GDN_UB_VIEW(ub_, UbLayout, norm_weight_fp);
        auto weight_bf = GDN_UB_VIEW(ub_, UbLayout, norm_weight_bf);
        if (norm_weight_fp32_) {
            GlobalTensor<float> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_raw_));
            LoadRows(weight, src, kHeadDim);
        } else {
            GlobalTensor<bfloat16_t> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_raw_));
            LoadRows(weight_bf, src, kHeadDim);
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
        if (!norm_weight_fp32_) {
            Cast(weight, weight_bf, RoundMode::CAST_NONE, kHeadDim);
        }
    }

    __aicore__ inline void ApplyGatedRmsNorm(int32_t norm_rows)
    {
        using namespace AscendC;
        auto outputs = GDN_UB_VIEW(ub_, UbLayout, outputs);
        auto norm_z = GDN_UB_VIEW(ub_, UbLayout, norm_z);
        auto norm_weight_fp = GDN_UB_VIEW(ub_, UbLayout, norm_weight_fp);
        auto norm_x = GDN_UB_VIEW(ub_, UbLayout, norm_x);
        auto norm_gate = GDN_UB_VIEW(ub_, UbLayout, norm_gate);
        auto norm_exp = GDN_UB_VIEW(ub_, UbLayout, norm_exp);
        auto norm_square = GDN_UB_VIEW(ub_, UbLayout, norm_square);
        auto norm_reductions = GDN_UB_VIEW(ub_, UbLayout, norm_reductions);
        auto norm_rstd_blocks = GDN_UB_VIEW(ub_, UbLayout, norm_rstd_blocks);
        auto reduce_tmp = GDN_UB_VIEW(ub_, UbLayout, reduce_tmp);

        const int32_t norm_elements = norm_rows * kHeadDim;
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

        Duplicate(norm_reductions, 0.0f, kFloatsPerBlock);
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < norm_rows; ++i) {
            ReduceSum(norm_reductions[i], norm_square[i * kHeadDim], reduce_tmp, kHeadDim);
            PipeBarrier<PIPE_V>();
        }
        Muls(norm_reductions, norm_reductions, 1.0f / kHeadDim, kFloatsPerBlock);
        PipeBarrier<PIPE_V>();
        InverseNorm(norm_reductions, norm_rstd_blocks, norm_eps_, kFloatsPerBlock);
        Brcb(norm_rstd_blocks, norm_reductions, 1, BrcbRepeatParams(1, kBlocksPerRepeat));
        PipeBarrier<PIPE_V>();
        // Each repeat advances one head row and broadcasts its reciprocal RMS.
        constexpr uint8_t row_blocks = kHeadDim / kFloatsPerBlock;
        for (int32_t col = 0; col < kHeadDim; col += kVectorWidth) {
            Mul(norm_exp[col], norm_x[col], norm_rstd_blocks, kVectorWidth, norm_rows,
                BinaryRepeatParams(1, 1, 0, row_blocks, row_blocks, 1));
        }
        PipeBarrier<PIPE_V>();
        for (int32_t col = 0; col < kHeadDim; col += kVectorWidth) {
            Mul(norm_x[col], norm_exp[col], norm_weight_fp[col], kVectorWidth, norm_rows,
                BinaryRepeatParams(1, 1, 1, row_blocks, row_blocks, 0));
        }
        PipeBarrier<PIPE_V>();
        Mul(norm_x, norm_x, norm_gate, norm_elements);
        PipeBarrier<PIPE_V>();
        Cast(outputs, norm_x, RoundMode::CAST_RINT, norm_elements);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessVec()
    {
        using namespace AscendC;

        auto outputs = GDN_UB_VIEW(ub_, UbLayout, outputs);
        GlobalTensor<bfloat16_t> norm_z_gm;
        if (norm_mode_ != 0) {
            norm_z_gm.SetGlobalBuffer(norm_z_raw_);
            LoadNormWeight();
        }

        // MIX_AIC_1_2 pairs two AIVs per Cube job. The sub-block ID splits the value heads.
        const int32_t group = GetBlockIdx() / 2;
        const int32_t sid = GetSubBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * num_k_heads_;

        for (int32_t wave = 0, job = group; job < active_jobs; ++wave, job += kCubeCores) {
            // Alternate the larger group between AIVs when the split is uneven.
            const int32_t part = sid ^ (wave & kExtraHead);
            const int32_t first = part * kMaxHeadsPerAiv;
            const int32_t owned = kMaxHeadsPerAiv - part * kExtraHead;
            const int32_t width = owned * kHeadDim;
            const int32_t row = job / num_k_heads_;
            const int32_t head = (job % num_k_heads_) * kValueHeadsPerKey + first;
            const int32_t m_off = (1 + row) * kMetaWidth;
            const int32_t page = slots_.GetValue(m_off);
            const int32_t begin = slots_.GetValue(m_off + 2);
            const int32_t count = slots_.GetValue(m_off + 3) - begin;

            if (page > 0 && page < pages_) {
                LoadRows(GDN_UB_VIEW(ub_, UbLayout, gates),
                         gate_[static_cast<int64_t>(job) * kGateElems], kGateElems);
                LoadRows(GDN_UB_VIEW(ub_, UbLayout, keys),
                         packed_[static_cast<int64_t>(job) * kPackedElems], count * kHeadDim);
                LoadRows(GDN_UB_VIEW(ub_, UbLayout, values_bf16),
                         v_[static_cast<int64_t>(begin) * value_stride_ + head * kHeadDim],
                         width, count, value_stride_ - width);
                if (norm_mode_ != 0) {
                    LoadRows(GDN_UB_VIEW(ub_, UbLayout, norm_z),
                             norm_z_gm[static_cast<int64_t>(begin) * out_row_stride_ + head * kHeadDim],
                             width, count, out_row_stride_ - width);
                }

                CrossCoreWaitFlag(kProjectionReady);
                const int32_t ws = group * kCubeDepth + (wave % kCubeDepth);
                LoadRows(GDN_UB_VIEW(ub_, UbLayout, proj),
                         yws_[static_cast<int64_t>(ws) * kProjWsElems + first * kHeadDim],
                         width, kPackedRows, kStateN - width);
                LoadRows(GDN_UB_VIEW(ub_, UbLayout, gram),
                         gws_[static_cast<int64_t>(ws) * kCubeTileElems], kCubeTileElems);
                CrossCoreSetFlag<2, PIPE_MTE2>(kProjectionConsumed);

                vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_S>();
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
                ComputeUpdates(first, owned, count);
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_MTE3>();
                StoreReplay(page, head, owned, count);
                if (norm_mode_ != 0) {
                    PipeBarrier<PIPE_V>();
                    ApplyGatedRmsNorm(count * owned);
                }
            } else {
                // Cube signals every job, including pages without a projection.
                CrossCoreWaitFlag(kProjectionReady);
                CrossCoreSetFlag<2, PIPE_MTE2>(kProjectionConsumed);
                Duplicate(outputs, static_cast<bfloat16_t>(0.0f), count * width);
                PipeBarrier<PIPE_V>();
            }
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_MTE3>();
            DataCopyPad(
                output_[static_cast<int64_t>(begin) * out_row_stride_ + head * kHeadDim],
                outputs,
                DataCopyExtParams{
                    static_cast<uint16_t>(count),
                    static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((out_row_stride_ - width) * sizeof(bfloat16_t)),
                    0});
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE3_V>();
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE3_S>();
        }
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
    int32_t num_k_heads_{}, out_row_stride_{};
    int64_t replay_page_stride_{0};
    int32_t replay_head_stride_{0};
    float norm_eps_{1e-6f};
    bool prefetch_state_{false}, norm_weight_fp32_{false};
};

}  // namespace

#define DEFINE_GDN_VERIFY_BF16_KERNEL(NAME, V_HEADS_PER_K)                                                  \
    extern "C" __global__ __aicore__ void NAME(                                                             \
        GM_ADDR q, GM_ADDR k, GM_ADDR a, GM_ADDR b, GM_ADDR alog, GM_ADDR bias,                             \
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,                             \
        GM_ADDR state, GM_ADDR slots, GM_ADDR packed, GM_ADDR gate,                                         \
        GM_ADDR yws, GM_ADDR gws, GM_ADDR v, GM_ADDR replay,                                                \
        GM_ADDR output, GM_ADDR norm_z, GM_ADDR norm_w,                                                     \
        int32_t pages, int64_t replay_page_stride, int32_t replay_head_stride, int32_t value_stride,        \
        float norm_eps, int32_t num_k_heads, int32_t prefetch_state,                                        \
        int32_t norm_mode, int32_t norm_weight_fp32)                                                        \
    {                                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                                  \
        GdnRecoverSSMVerifyBf16CubeKernel<V_HEADS_PER_K> op;                                                \
        op.Init(state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,                    \
                pages, replay_page_stride, replay_head_stride, value_stride, norm_eps, num_k_heads,         \
                prefetch_state, norm_mode, norm_weight_fp32);                                               \
        op.Pack(q, k, a, b, alog, bias, slots, packed, gate,                                                \
                q_stride, k_stride, a_stride, b_stride);                                                    \
        op.Process();                                                                                       \
    }                                                                                                       \
    namespace vllm_ascend {                                                                                 \
    extern void NAME##_impl(                                                                                \
        void* stream, void* q, void* k, void* a, void* b, void* alog, void* bias,                           \
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,                             \
        void* state, void* slots, void* packed, void* gate,                                                 \
        void* yws, void* gws, void* v, void* replay, void* output, void* norm_z, void* norm_w,              \
        int32_t pages, int64_t replay_page_stride, int32_t replay_head_stride, int32_t value_stride,        \
        float norm_eps, int32_t num_k_heads, bool prefetch_state, int32_t norm_mode, bool norm_weight_fp32) \
    {                                                                                                       \
        NAME<<<kCubeCores, nullptr, stream>>>(                                                              \
            q, k, a, b, alog, bias, q_stride, k_stride, a_stride, b_stride,                                 \
            state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,                        \
            pages, replay_page_stride, replay_head_stride, value_stride, norm_eps, num_k_heads,             \
            prefetch_state ? 1 : 0, norm_mode, norm_weight_fp32 ? 1 : 0);                                   \
    }                                                                                                       \
    }

DEFINE_GDN_VERIFY_BF16_KERNEL(gdn_recoverssm_verify_bf16_h2, 2)
DEFINE_GDN_VERIFY_BF16_KERNEL(gdn_recoverssm_verify_bf16_h3, 3)
#undef DEFINE_GDN_VERIFY_BF16_KERNEL
