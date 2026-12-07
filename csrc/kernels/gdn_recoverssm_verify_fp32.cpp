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
#include "types.h"

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace {

constexpr int32_t kVerifyHeadDim = 128;
constexpr int32_t kVerifyRecordUbPitch = 264;
constexpr int32_t kVerifyRecordGmPitch = 257;
constexpr int32_t kVerifyMaxHeads = 32;
constexpr float kVerifyInvSqrt128 = 0x1.6a09e6p-4f;

}  // namespace

class GdnRecoverSSMVerifyFp32Kernel {
public:
    __aicore__ inline GdnRecoverSSMVerifyFp32Kernel() = default;

    __aicore__ inline void Init(
        GM_ADDR log_a_gm,
        GM_ADDR a_gm,
        GM_ADDR b_gm,
        GM_ADDR bias_gm,
        GM_ADDR q_gm,
        GM_ADDR k_gm,
        GM_ADDR v_gm,
        GM_ADDR state_gm,
        GM_ADDR replay_gm,
        GM_ADDR starts_gm,
        GM_ADDR slots_gm,
        GM_ADDR out_gm,
        int32_t rows,
        int32_t hk,
        int32_t hv,
        int64_t state_stride,
        int64_t replay_stride,
        int32_t index_stride,
        int32_t a_stride,
        int32_t b_stride,
        int32_t v_stride)
    {
        rows_ = rows;
        hk_ = hk;
        hv_ = hv;
        gqa_ = hv / hk;
        q_pitch_ = hk * kVerifyHeadDim;
        v_pitch_ = hv * kVerifyHeadDim;
        gate_pitch_ = ((hv + 15) / 16) * 16;
        state_stride_ = state_stride;
        replay_stride_ = replay_stride;
        index_stride_ = index_stride;
        a_stride_ = a_stride;
        b_stride_ = b_stride;
        v_stride_ = v_stride;

        log_a_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(log_a_gm));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias_gm));
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_gm));
        state_raw_ = reinterpret_cast<__gm__ float*>(state_gm);
        replay_raw_ = reinterpret_cast<__gm__ float*>(replay_gm);
        starts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(starts_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

        // 32-byte aligned UB budget (~156 KB total, fits A3 192 KB UB).
        pipe_.InitBuffer(ub_, 164 * 1024);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        constexpr int32_t tile = kVerifyHeadDim;
        uint32_t off = 0;
        auto checkpoint = AllocUb<float>(tile * 128, off);
        auto scratch = AllocUb<float>(tile * 128, off);
        auto query_bf16 = AllocUb<bfloat16_t>(512, off);
        auto key_bf16 = AllocUb<bfloat16_t>(512, off);
        auto value_bf16 = AllocUb<bfloat16_t>(4 * tile, off);
        auto queries = AllocUb<float>(512, off);
        auto keys = AllocUb<float>(512, off);
        auto values = AllocUb<float>(4 * tile, off);
        auto outputs = AllocUb<bfloat16_t>(4 * tile, off);
        auto records = AllocUb<float>(4 * kVerifyRecordUbPitch, off);
        auto outer = AllocUb<float>(tile * 8, off);
        auto projection = AllocUb<float>(tile, off);
        auto a_bf16 = AllocUb<bfloat16_t>(4 * kVerifyMaxHeads, off);
        auto b_bf16 = AllocUb<bfloat16_t>(4 * kVerifyMaxHeads, off);
        auto bias_bf16 = AllocUb<bfloat16_t>(kVerifyMaxHeads, off);
        auto a_fp32 = AllocUb<float>(4 * kVerifyMaxHeads, off);
        auto b_fp32 = AllocUb<float>(4 * kVerifyMaxHeads, off);
        auto bias_fp32 = AllocUb<float>(kVerifyMaxHeads, off);
        auto a_log_fp32 = AllocUb<float>(kVerifyMaxHeads, off);
        auto gate_lanes = AllocUb<float>(16, off);
        auto rounded = AllocUb<bfloat16_t>(16, off);

        GlobalTensor<float> state;
        GlobalTensor<float> replay;

        const int32_t total_jobs = rows_ * hv_;
        const int32_t block_num = GetBlockNum();
        const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
        const BinaryRepeatParams sum(1, 1, 1, 16, 16, 16);
        const BinaryRepeatParams expand(1, 0, 1, 16, 1, 0);

        for (int32_t job = GetBlockIdx(); job < total_jobs; job += block_num) {
            const int32_t row = job / hv_;
            const int32_t head = job % hv_;
            const int32_t slot = slots_.GetValue(row * index_stride_);
            const int32_t begin = starts_.GetValue(row);
            const int32_t count = starts_.GetValue(row + 1) - begin;

            if (count > 0 && count <= 4 && slot > 0) {
                state.SetGlobalBuffer(state_raw_ + static_cast<int64_t>(slot) * state_stride_);
                replay.SetGlobalBuffer(replay_raw_ + static_cast<int64_t>(slot) * replay_stride_);

                DataCopyPad(
                    checkpoint,
                    state[head * 16384],
                    DataCopyExtParams{1, static_cast<uint32_t>(tile * 128 * sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                DataCopyPad(
                    query_bf16,
                    q_[begin * q_pitch_ + (head / gqa_) * 128],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(128 * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((q_pitch_ - 128) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    key_bf16,
                    k_[begin * q_pitch_ + (head / gqa_) * 128],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(128 * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((q_pitch_ - 128) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    value_bf16,
                    v_[begin * v_stride_ + head * 128],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(tile * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((v_stride_ - tile) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    a_bf16,
                    a_[begin * a_stride_],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(hv_ * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((a_stride_ - hv_) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    b_bf16,
                    b_[begin * b_stride_],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(hv_ * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((b_stride_ - hv_) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    bias_bf16,
                    bias_[0],
                    DataCopyExtParams{1, static_cast<uint32_t>(hv_ * sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    a_log_fp32,
                    log_a_[0],
                    DataCopyExtParams{1, static_cast<uint32_t>(hv_ * sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});

                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);

                Cast(queries, query_bf16, RoundMode::CAST_NONE, count * 128);
                Cast(keys, key_bf16, RoundMode::CAST_NONE, count * 128);
                Cast(values, value_bf16, RoundMode::CAST_NONE, count * tile);
                Cast(a_fp32, a_bf16, RoundMode::CAST_NONE, count * gate_pitch_);
                Cast(b_fp32, b_bf16, RoundMode::CAST_NONE, count * gate_pitch_);
                Cast(bias_fp32, bias_bf16, RoundMode::CAST_NONE, hv_);
                PipeBarrier<PIPE_V>();
                Muls(queries, queries, kVerifyInvSqrt128, count * 128);

                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);

                float xs[4], dec[4], bet[4];
                const float bias_value = bias_fp32.GetValue(head);
                const float log_value = a_log_fp32.GetValue(head);
                for (int32_t st = 0; st < count; ++st) {
                    xs[st] = a_fp32.GetValue(st * gate_pitch_ + head) + bias_value;
                    gate_lanes.SetValue(st, xs[st]);
                    gate_lanes.SetValue(8 + st, -b_fp32.GetValue(st * gate_pitch_ + head));
                }
                gate_lanes.SetValue(4, log_value);
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Exp(gate_lanes, gate_lanes, 16);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);

                const float exp_a = gate_lanes.GetValue(4);
                for (int32_t st = 0; st < count; ++st) {
                    bet[st] = 1.0f / (gate_lanes.GetValue(8 + st) + 1.0f);
                    gate_lanes.SetValue(st, gate_lanes.GetValue(st) + 1.0f);
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Ln(gate_lanes, gate_lanes, 8);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);

                for (int32_t st = 0; st < count; ++st) {
                    gate_lanes.SetValue(st, -exp_a * (xs[st] <= 20.0f ? gate_lanes.GetValue(st) : xs[st]));
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Exp(gate_lanes, gate_lanes, 8);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);

                for (int32_t st = 0; st < count; ++st) {
                    dec[st] = gate_lanes.GetValue(st);
                    gate_lanes.SetValue(8 + st, bet[st]);
                    records.SetValue(st * kVerifyRecordUbPitch + 256, dec[st]);
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Cast(rounded, gate_lanes[8], RoundMode::CAST_RINT, 8);
                PipeBarrier<PIPE_V>();
                Cast(gate_lanes[8], rounded, RoundMode::CAST_NONE, 8);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);
                for (int32_t st = 0; st < count; ++st) {
                    bet[st] = gate_lanes.GetValue(8 + st);
                }

                for (int32_t st = 0; st < count; ++st) {
                    auto key = keys[st * 128];
                    auto query = queries[st * 128];
                    auto record = records[st * kVerifyRecordUbPitch];
                    Muls(checkpoint, checkpoint, dec[st], tile * 128);
                    PipeBarrier<PIPE_V>();
                    Mul(scratch, checkpoint, key, uint64_t(64), tile, broadcast);
                    Mul(scratch[64], checkpoint[64], key[64], uint64_t(64), tile, broadcast);
                    PipeBarrier<PIPE_V>();
                    Add(scratch, scratch, scratch[64], uint64_t(64), tile, sum);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(projection, scratch, uint64_t(64), tile, 1, 1, 16);
                    PipeBarrier<PIPE_V>();
                    Sub(record, values[st * tile], projection, tile);
                    PipeBarrier<PIPE_V>();
                    Muls(record, record, bet[st], tile);
                    PipeBarrier<PIPE_V>();
                    Brcb(outer, record, tile / 8, BrcbRepeatParams(1, 8));
                    PipeBarrier<PIPE_V>();
                    Mul(scratch, outer, key, uint64_t(64), tile, expand);
                    Mul(scratch[64], outer, key[64], uint64_t(64), tile, expand);
                    PipeBarrier<PIPE_V>();
                    Add(checkpoint, checkpoint, scratch, tile * 128);
                    PipeBarrier<PIPE_V>();
                    Mul(scratch, checkpoint, query, uint64_t(64), tile, broadcast);
                    Mul(scratch[64], checkpoint[64], query[64], uint64_t(64), tile, broadcast);
                    PipeBarrier<PIPE_V>();
                    Add(scratch, scratch, scratch[64], uint64_t(64), tile, sum);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(projection, scratch, uint64_t(64), tile, 1, 1, 16);
                    PipeBarrier<PIPE_V>();
                    Cast(outputs[st * tile], projection, RoundMode::CAST_RINT, tile);
                    DataCopy(record[128], key, 128);
                }

                PipeBarrier<PIPE_ALL>();
                DataCopyPad(
                    out_[(begin * hv_ + head) * 128],
                    outputs,
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(tile * sizeof(bfloat16_t)),
                        0,
                        static_cast<uint32_t>((v_pitch_ - tile) * sizeof(bfloat16_t)),
                        0});
                DataCopyPad(
                    replay[head * (4 * kVerifyRecordGmPitch)],
                    records,
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(kVerifyRecordGmPitch * sizeof(float)),
                        0,
                        0,
                        0});
            } else if (count > 0 && count <= 4) {
                Duplicate(outputs, static_cast<bfloat16_t>(0.0f), count * tile);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(
                    out_[(begin * hv_ + head) * 128],
                    outputs,
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(tile * sizeof(bfloat16_t)),
                        0,
                        static_cast<uint32_t>((v_pitch_ - tile) * sizeof(bfloat16_t)),
                        0});
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> AllocUb(uint32_t count, uint32_t& off)
    {
        auto t = ub_.GetWithOffset<T>(count, off);
        off = (off + count * static_cast<uint32_t>(sizeof(T)) + 31u) & ~31u;
        return t;
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<float> log_a_;
    AscendC::GlobalTensor<bfloat16_t> a_;
    AscendC::GlobalTensor<bfloat16_t> b_;
    AscendC::GlobalTensor<bfloat16_t> bias_;
    AscendC::GlobalTensor<bfloat16_t> q_;
    AscendC::GlobalTensor<bfloat16_t> k_;
    AscendC::GlobalTensor<bfloat16_t> v_;
    __gm__ float* state_raw_{nullptr};
    __gm__ float* replay_raw_{nullptr};
    AscendC::GlobalTensor<int32_t> starts_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<bfloat16_t> out_;
    int32_t rows_{0};
    int32_t hk_{0};
    int32_t hv_{0};
    int32_t gqa_{1};
    int32_t q_pitch_{0};
    int32_t v_pitch_{0};
    int32_t gate_pitch_{16};
    int64_t state_stride_{0};
    int64_t replay_stride_{0};
    int32_t index_stride_{1};
    int32_t a_stride_{0};
    int32_t b_stride_{0};
    int32_t v_stride_{0};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_verify_fp32_kernel(
    GM_ADDR log_a,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR bias,
    GM_ADDR q,
    GM_ADDR k,
    GM_ADDR v,
    GM_ADDR state,
    GM_ADDR replay,
    GM_ADDR starts,
    GM_ADDR slots,
    GM_ADDR out,
    int32_t rows,
    int32_t hk,
    int32_t hv,
    int64_t state_stride,
    int64_t replay_stride,
    int32_t index_stride,
    int32_t a_stride,
    int32_t b_stride,
    int32_t v_stride)
{
    GdnRecoverSSMVerifyFp32Kernel op;
    op.Init(
        log_a, a, b, bias, q, k, v, state, replay, starts, slots, out,
        rows, hk, hv, state_stride, replay_stride, index_stride, a_stride, b_stride, v_stride);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_verify_fp32_impl(
    void* stream,
    void* log_a,
    void* a,
    void* b,
    void* bias,
    void* q,
    void* k,
    void* v,
    void* state,
    void* replay,
    void* starts,
    void* slots,
    void* out,
    int32_t rows,
    int32_t hk,
    int32_t hv,
    int64_t state_stride,
    int64_t replay_stride,
    int32_t index_stride,
    int32_t a_stride,
    int32_t b_stride,
    int32_t v_stride,
    uint32_t block_dim)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    gdn_recoverssm_verify_fp32_kernel<<<block_dim, nullptr, stream>>>(
        log_a, a, b, bias, q, k, v, state, replay, starts, slots, out,
        rows, hk, hv, state_stride, replay_stride, index_stride, a_stride, b_stride, v_stride);
#endif
}

}  // namespace vllm_ascend
