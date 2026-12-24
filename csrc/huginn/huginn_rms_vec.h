// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.
#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void huginn_rms_vec(GM_ADDR x_, GM_ADDR residual_, GM_ADDR weight_, GM_ADDR out_, int32_t rows, int32_t add_residual, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> residual((__gm__ bfloat16_t*)residual_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_MTE3, 0, 0> ev_mte2_mte3_ready_1;  // guards data #88
    SEvent<PIPE_MTE3, PIPE_MTE2, 1, 0> ev_mte3_mte2_valid_1;  // guards data #89
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d0_1;  // guards data, other, weight_bf16 #94
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_d0_1;  // guards data, other, weight_bf16 #95
    SEvent<PIPE_MTE2, PIPE_V, 0, 1> ev_mte2_v_ready_d1_1;  // guards data, other, weight_bf16 #96
    SEvent<PIPE_V, PIPE_MTE2, 1, 1> ev_v_mte2_valid_d1_1;  // guards data, other, weight_bf16 #97
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards data #114
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards data #115
    const Tensor<bfloat16_t, Position::UB> data((uint64_t)(0));  // #1
    const Tensor<bfloat16_t, Position::UB> other((uint64_t)(10560));  // #2
    const Tensor<bfloat16_t, Position::UB> weight_bf16((uint64_t)(21120));  // #3
    const Tensor<float, Position::UB> value((uint64_t)(31680));  // #4
    const Tensor<float, Position::UB> coeff((uint64_t)(52800));  // #5
    const Tensor<float, Position::UB> square((uint64_t)(73920));  // #6
    const Tensor<float, Position::UB> partial((uint64_t)(95168));  // #7
    const Tensor<float, Position::UB> pair((uint64_t)(95680));  // #8
    const Tensor<float, Position::UB> total((uint64_t)(95936));  // #9
    const Tensor<float, Position::UB> block((uint64_t)(96192));  // #10
    const Tensor<float, Position::UB> scale((uint64_t)(96448));  // #11
    const int32_t vec_count = GetVecNum();  // #12
    const int32_t idiv_1 = rows / vec_count;  // #120
    const int32_t idiv_2 = rows % vec_count;  // #121
    const bool idiv_3 = idiv_2 != 0;  // #122
    const bool idiv_7 = idiv_3 && true;  // #126
    const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #127
    const int32_t rows_per_core = idiv_1 + idiv_8;  // #13
    const int32_t vec_id = GetVecIdx();  // #14
    const int32_t begin = vec_id * rows_per_core;  // #15
    const int32_t end = Min(rows, begin + rows_per_core);  // #16 #17
    if (begin < end) {  // #18 #21
        ev_v_mte2_valid_d0_1.wait();  // #98
        gm_to_ub_pad(weight_bf16, weight, 1, 10560, 0, 0);  // #19
        ev_mte2_v_ready_d0_1.set();  // #99
        ev_mte2_v_ready_d0_1.wait();  // #100
        SetMaskCount();  // #20
        SetVectorMask(5280);  // #20
        vconv_bf162f32(coeff.ptr(), weight_bf16.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #20
        SetMaskNorm();  // #20
        ResetMask();  // #20
        ev_v_mte2_valid_d0_1.set();  // #110
    }
    for (int32_t row = begin; row < end; row += 1) {  // #87
        const GMTensor<bfloat16_t> view = x[(row * 5280)];  // #24
        ev_mte3_mte2_valid_1.wait();  // #90
        ev_v_mte2_valid_d0_1.wait();  // #101
        gm_to_ub_pad(data, view, 1, 10560, 0, 0);  // #25
        ev_mte2_v_ready_d0_1.set();  // #102
        ev_mte2_v_ready_d0_1.wait();  // #103
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #26
        SetMaskCount();  // #26
        SetVectorMask(5280);  // #26
        vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #26
        SetMaskNorm();  // #26
        ResetMask();  // #26
        ev_v_mte2_valid_d0_1.set();  // #104
        ev_v_mte2_valid_d0_1.wait();  // #105
        ev_mte3_v_valid_1.wait();  // #116
        if (add_residual != 0) {  // #27 #38
            const GMTensor<bfloat16_t> view_1 = residual[(row * 5280)];  // #30
            ev_v_mte2_valid_d1_1.wait();  // #106
            gm_to_ub_pad(other, view_1, 1, 10560, 0, 0);  // #31
            const Tensor<float, Position::UB> view_2 = square;  // #32
            ev_mte2_v_ready_d1_1.set();  // #107
            ev_mte2_v_ready_d1_1.wait();  // #108
            SetMaskCount();  // #33
            SetVectorMask(5280);  // #33
            vconv_bf162f32(view_2.ptr(), other.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #33
            SetMaskNorm();  // #33
            ResetMask();  // #33
            const Tensor<float, Position::UB> view_3 = square;  // #34
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #35
            SetMaskCount();  // #35
            SetVectorMask(5280);  // #35
            vadd(value.ptr(), value.ptr(), view_3.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #35
            SetMaskNorm();  // #35
            ResetMask();  // #35
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #36
            SetMaskCount();  // #36
            SetVectorMask(5280);  // #36
            vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #36
            SetMaskNorm();  // #36
            ResetMask();  // #36
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #37
            SetMaskCount();  // #37
            SetVectorMask(5280);  // #37
            vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #37
            SetMaskNorm();  // #37
            ResetMask();  // #37
            ev_v_mte2_valid_d1_1.set();  // #109
        }
        ev_mte2_v_ready_d0_1.set();  // #111
        ev_mte2_v_ready_d0_1.wait();  // #112
        const Tensor<float, Position::UB> view_4 = square[5280];  // #39
        SetMaskCount();  // #40
        SetVectorMask(32);  // #40
        vector_dup(view_4.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #40
        SetMaskNorm();  // #40
        ResetMask();  // #40
        const Tensor<float, Position::UB> view_5 = square;  // #41
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #42
        SetMaskCount();  // #42
        SetVectorMask(5280);  // #42
        vmul(view_5.ptr(), value.ptr(), value.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #42
        SetMaskNorm();  // #42
        ResetMask();  // #42
        vector_dup(partial.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #43
        vector_dup(pair.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #44
        vector_dup(total.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #45
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #46
        SetVectorMaskByCount(64);  // #46
        vcadd(partial.ptr(), square.ptr(), (uint8_t)(83), 1, 1, 8, 0);  // #46
        ResetMask();  // #46
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #47
        SetVectorMaskByCount(64);  // #47
        vcadd(pair.ptr(), partial.ptr(), (uint8_t)(2), 1, 1, 8, 0);  // #47
        ResetMask();  // #47
        const Tensor<float, Position::UB> view_6 = total;  // #48
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #49
        SetVectorMaskByCount(2);  // #49
        vcadd(view_6.ptr(), pair.ptr(), (uint8_t)(1), 1, 1, 0, 0);  // #49
        ResetMask();  // #49
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #50
        SetMaskCount();  // #50
        SetVectorMask(8);  // #50
        vmuls(total.ptr(), total.ptr(), (float)(0.0001893939393939394f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #50
        SetMaskNorm();  // #50
        ResetMask();  // #50
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #51
        SetMaskCount();  // #51
        SetVectorMask(8);  // #51
        vadds(total.ptr(), total.ptr(), (float)(1e-06f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #51
        SetMaskNorm();  // #51
        ResetMask();  // #51
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #52
        SetMaskCount();  // #52
        SetVectorMask(8);  // #52
        vrsqrt(pair.ptr(), total.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #52
        SetMaskNorm();  // #52
        ResetMask();  // #52
        const Tensor<float, Position::UB> view_7 = block;  // #53
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #54
        SetMaskCount();  // #54
        SetVectorMask(8);  // #54
        vmul(view_7.ptr(), pair.ptr(), pair.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #54
        SetMaskNorm();  // #54
        ResetMask();  // #54
        const Tensor<float, Position::UB> view_8 = block;  // #55
        const Tensor<float, Position::UB> view_9 = block;  // #56
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #57
        SetMaskCount();  // #57
        SetVectorMask(8);  // #57
        vmul(view_8.ptr(), view_9.ptr(), total.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #57
        SetMaskNorm();  // #57
        ResetMask();  // #57
        const Tensor<float, Position::UB> view_10 = block;  // #58
        const Tensor<float, Position::UB> view_11 = block;  // #59
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #60
        SetMaskCount();  // #60
        SetVectorMask(8);  // #60
        vmuls(view_10.ptr(), view_11.ptr(), (float)(-0.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #60
        SetMaskNorm();  // #60
        ResetMask();  // #60
        const Tensor<float, Position::UB> view_12 = block;  // #61
        const Tensor<float, Position::UB> view_13 = block;  // #62
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #63
        SetMaskCount();  // #63
        SetVectorMask(8);  // #63
        vadds(view_12.ptr(), view_13.ptr(), (float)(1.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #63
        SetMaskNorm();  // #63
        ResetMask();  // #63
        const Tensor<float, Position::UB> view_14 = block;  // #64
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #65
        SetMaskCount();  // #65
        SetVectorMask(8);  // #65
        vmul(total.ptr(), pair.ptr(), view_14.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #65
        SetMaskNorm();  // #65
        ResetMask();  // #65
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #66
        ResetMask();  // #66
        vbrcb((__ubuf__ uint32_t*)(block.ptr()), (__ubuf__ uint32_t*)(total.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #66
        const Tensor<float, Position::UB> view_15 = block;  // #67
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #68
        ResetMask();  // #68
        vbrcb((__ubuf__ uint32_t*)(scale.ptr()), (__ubuf__ uint32_t*)(view_15.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #68
        const Tensor<float, Position::UB> view_16 = value;  // #69
        const Tensor<float, Position::UB> view_17 = value;  // #70
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #71
        vmul(view_16.ptr(), view_17.ptr(), scale.ptr(), (uint8_t)(82), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #71
        const Tensor<float, Position::UB> view_18 = value[5248];  // #72
        const Tensor<float, Position::UB> view_19 = value[5248];  // #73
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #74
        SetVectorMaskByCount(32);  // #74
        vmul(view_18.ptr(), view_19.ptr(), scale.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)1);  // #74
        ResetMask();  // #74
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #75
        SetMaskCount();  // #75
        SetVectorMask(5280);  // #75
        vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #75
        SetMaskNorm();  // #75
        ResetMask();  // #75
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #76
        SetMaskCount();  // #76
        SetVectorMask(5280);  // #76
        vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #76
        SetMaskNorm();  // #76
        ResetMask();  // #76
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #77
        SetMaskCount();  // #77
        SetVectorMask(5280);  // #77
        vmul(value.ptr(), value.ptr(), coeff.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #77
        SetMaskNorm();  // #77
        ResetMask();  // #77
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #78
        SetMaskCount();  // #78
        SetVectorMask(5280);  // #78
        vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #78
        SetMaskNorm();  // #78
        ResetMask();  // #78
        const GMTensor<bfloat16_t> view_20 = out[(row * 5280)];  // #81
        ev_mte2_mte3_ready_1.set();  // #91
        ev_mte2_mte3_ready_1.wait();  // #92
        ev_v_mte3_ready_1.set();  // #117
        ev_v_mte3_ready_1.wait();  // #118
        ub_to_gm_pad(view_20, data, 1, 10560, 0, 0);  // #82
        ev_mte3_mte2_valid_1.set();  // #93
        ev_v_mte2_valid_d0_1.set();  // #113
        ev_mte3_v_valid_1.set();  // #119
    }
    return;  // #86
}
