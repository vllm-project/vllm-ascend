// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.
#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void huginn_qk_rope_vec(GM_ADDR qkv_, GM_ADDR bias_, GM_ADDR cos__, GM_ADDR signed_sin_, GM_ADDR swap_, GM_ADDR q_, GM_ADDR k_, int32_t rows, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> qkv((__gm__ bfloat16_t*)qkv_);
    GMTensor<bfloat16_t> bias((__gm__ bfloat16_t*)bias_);
    GMTensor<float> cos_((__gm__ float*)cos__);
    GMTensor<float> signed_sin((__gm__ float*)signed_sin_);
    GMTensor<uint32_t> swap((__gm__ uint32_t*)swap_);
    GMTensor<bfloat16_t> q((__gm__ bfloat16_t*)q_);
    GMTensor<bfloat16_t> k((__gm__ bfloat16_t*)k_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_MTE3, 0, 0> ev_mte2_mte3_ready_1;  // guards payload #112
    SEvent<PIPE_MTE3, PIPE_MTE2, 1, 0> ev_mte3_mte2_valid_1;  // guards payload #113
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d0_1;  // guards bias_bf16, cos_f32, offsets, payload, sin_f32 #118
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_d0_1;  // guards bias_bf16, cos_f32, offsets, payload, sin_f32 #119
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d1_1;  // guards bias_bf16, cos_f32, offsets, payload, sin_f32 #120
    SEvent<PIPE_V, PIPE_MTE2, 1, 1> ev_v_mte2_valid_d1_1;  // guards bias_bf16, cos_f32, offsets, payload, sin_f32 #121
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards payload #130
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards payload #131
    const Tensor<bfloat16_t, Position::UB> payload((uint64_t)(0));  // #1
    const Tensor<bfloat16_t, Position::UB> bias_bf16((uint64_t)(192));  // #2
    const Tensor<float, Position::UB> original((uint64_t)(384));  // #3
    const Tensor<float, Position::UB> other((uint64_t)(896));  // #4
    const Tensor<float, Position::UB> cos_f32((uint64_t)(1408));  // #5
    const Tensor<float, Position::UB> sin_f32((uint64_t)(1792));  // #6
    const Tensor<uint32_t, Position::UB> offsets((uint64_t)(2176));  // #7
    const int32_t tasks = rows * 110;  // #8
    const int32_t vec_count = GetVecNum();  // #9
    const int32_t idiv_1 = tasks / vec_count;  // #136
    const int32_t idiv_2 = tasks % vec_count;  // #137
    const bool idiv_3 = idiv_2 != 0;  // #138
    const bool idiv_4 = tasks < 0;  // #139
    const bool idiv_6 = idiv_4 == false;  // #141
    const bool idiv_7 = idiv_3 && idiv_6;  // #142
    const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #143
    const int32_t per_core = idiv_1 + idiv_8;  // #10
    const int32_t vec_id = GetVecIdx();  // #11
    const int32_t begin = vec_id * per_core;  // #12
    const int32_t end = Min(tasks, begin + per_core);  // #13 #14
    ev_v_mte2_valid_d0_1.wait();  // #122
    if (begin < end) {  // #15 #17
        gm_to_ub_pad(offsets, swap, 1, 512, 0, 0);  // #16
    }
    for (int32_t task = begin; task < end; task += 1) {  // #83
        const int32_t idiv_9 = task / 110;  // #144
        const int32_t idiv_10 = task % 110;  // #145
        const bool idiv_11 = idiv_10 != 0;  // #146
        const bool idiv_12 = task < 0;  // #147
        const bool idiv_14 = idiv_12 != false;  // #149
        const bool idiv_15 = idiv_11 && idiv_14;  // #150
        const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #151
        const int32_t row = idiv_9 - idiv_16;  // #18
        const int32_t head = ascrip::FloorMod<int32_t>(task, 110);  // #19
        const int32_t col = head * 96;  // #20
        const GMTensor<bfloat16_t> view = qkv[((row * 15840) + col)];  // #25
        ev_mte3_mte2_valid_1.wait();  // #114
        ev_v_mte2_valid_d1_1.wait();  // #124
        gm_to_ub_pad(payload, view, 1, 192, 31488, 0);  // #26
        const GMTensor<bfloat16_t> view_1 = bias[col];  // #29
        gm_to_ub_pad(bias_bf16, view_1, 1, 192, 20928, 0);  // #30
        const GMTensor<float> view_2 = cos_[(row * 96)];  // #33
        gm_to_ub_pad(cos_f32, view_2, 1, 384, 0, 0);  // #34
        const GMTensor<float> view_3 = signed_sin[(row * 96)];  // #37
        gm_to_ub_pad(sin_f32, view_3, 1, 384, 0, 0);  // #38
        const Tensor<float, Position::UB> view_4 = original;  // #39
        ev_mte2_v_ready_d1_1.set();  // #125
        ev_mte2_v_ready_d1_1.wait();  // #126
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #40
        SetMaskCount();  // #40
        SetVectorMask(96);  // #40
        vconv_bf162f32(view_4.ptr(), payload.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #40
        SetMaskNorm();  // #40
        ResetMask();  // #40
        const Tensor<float, Position::UB> view_5 = other;  // #41
        SetMaskCount();  // #42
        SetVectorMask(96);  // #42
        vconv_bf162f32(view_5.ptr(), bias_bf16.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #42
        SetMaskNorm();  // #42
        ResetMask();  // #42
        const Tensor<float, Position::UB> view_6 = original;  // #43
        const Tensor<float, Position::UB> view_7 = original;  // #44
        const Tensor<float, Position::UB> view_8 = other;  // #45
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #46
        SetMaskCount();  // #46
        SetVectorMask(96);  // #46
        vadd(view_6.ptr(), view_7.ptr(), view_8.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #46
        SetMaskNorm();  // #46
        ResetMask();  // #46
        const Tensor<float, Position::UB> view_9 = original;  // #47
        ev_mte3_v_valid_1.wait();  // #132
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #48
        SetMaskCount();  // #48
        SetVectorMask(96);  // #48
        vconv_f322bf16r(payload.ptr(), view_9.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #48
        SetMaskNorm();  // #48
        ResetMask();  // #48
        const Tensor<float, Position::UB> view_10 = original;  // #49
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #50
        SetMaskCount();  // #50
        SetVectorMask(96);  // #50
        vconv_bf162f32(view_10.ptr(), payload.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #50
        SetMaskNorm();  // #50
        ResetMask();  // #50
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #51
        ResetMask();  // #51
        vgather((__ubuf__ uint32_t*)(other.ptr()), offsets.ptr(), (uint32_t)((uint64_t)(original.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(2));  // #51
        const Tensor<float, Position::UB> view_11 = original;  // #52
        const Tensor<float, Position::UB> view_12 = original;  // #53
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #54
        SetMaskCount();  // #54
        SetVectorMask(96);  // #54
        vmul(view_11.ptr(), view_12.ptr(), cos_f32.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #54
        SetMaskNorm();  // #54
        ResetMask();  // #54
        const Tensor<float, Position::UB> view_13 = other;  // #55
        const Tensor<float, Position::UB> view_14 = other;  // #56
        SetMaskCount();  // #57
        SetVectorMask(96);  // #57
        vmul(view_13.ptr(), view_14.ptr(), sin_f32.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #57
        SetMaskNorm();  // #57
        ResetMask();  // #57
        const Tensor<float, Position::UB> view_15 = original;  // #58
        const Tensor<float, Position::UB> view_16 = original;  // #59
        const Tensor<float, Position::UB> view_17 = other;  // #60
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #61
        SetMaskCount();  // #61
        SetVectorMask(96);  // #61
        vadd(view_15.ptr(), view_16.ptr(), view_17.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #61
        SetMaskNorm();  // #61
        ResetMask();  // #61
        const Tensor<float, Position::UB> view_18 = original;  // #62
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #63
        SetMaskCount();  // #63
        SetVectorMask(96);  // #63
        vconv_f322bf16r(payload.ptr(), view_18.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #63
        SetMaskNorm();  // #63
        ResetMask();  // #63
        ev_mte2_mte3_ready_1.set();  // #115
        ev_mte2_mte3_ready_1.wait();  // #116
        ev_v_mte3_ready_1.set();  // #133
        ev_v_mte3_ready_1.wait();  // #134
        if (head < 55) {  // #64 #78
            const GMTensor<bfloat16_t> view_19 = q[((row * 5280) + col)];  // #69
            ub_to_gm_pad(view_19, payload, 1, 192, 0, 10368);  // #70
        } else {
            const int32_t key_col = col - 5280;  // #71
            const GMTensor<bfloat16_t> view_20 = k[((row * 5280) + key_col)];  // #76
            ub_to_gm_pad(view_20, payload, 1, 192, 0, 10368);  // #77
        }
        ev_mte3_mte2_valid_1.set();  // #117
        ev_v_mte2_valid_d1_1.set();  // #127
        ev_mte3_v_valid_1.set();  // #135
    }
    ev_mte2_v_ready_d0_1.set();  // #128
    ev_mte2_v_ready_d0_1.wait();  // #129
    ev_v_mte2_valid_d0_1.set();  // #123
    return;  // #82
}
