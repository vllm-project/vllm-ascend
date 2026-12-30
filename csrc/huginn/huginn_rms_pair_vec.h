// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.
#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void huginn_rms_pair_vec(GM_ADDR x_, GM_ADDR residual_, GM_ADDR first_weight_, GM_ADDR second_weight_, GM_ADDR intermediate_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> residual((__gm__ bfloat16_t*)residual_);
    GMTensor<bfloat16_t> first_weight((__gm__ bfloat16_t*)first_weight_);
    GMTensor<bfloat16_t> second_weight((__gm__ bfloat16_t*)second_weight_);
    GMTensor<bfloat16_t> intermediate((__gm__ bfloat16_t*)intermediate_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_MTE3, 0, 0> ev_mte2_mte3_ready_1;  // guards data #110
    SEvent<PIPE_MTE3, PIPE_MTE2, 1, 0> ev_mte3_mte2_valid_1;  // guards data #111
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_1;  // guards data, other, weight_bf16 #116
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_1;  // guards data, other, weight_bf16 #117
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards data #126
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards data #127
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
    ev_mte3_mte2_valid_1.wait();  // #112
    ev_v_mte2_valid_1.wait();  // #118
    gm_to_ub_pad(data, x, 1, 10560, 0, 0);  // #12
    gm_to_ub_pad(other, residual, 1, 10560, 0, 0);  // #13
    gm_to_ub_pad(weight_bf16, first_weight, 1, 10560, 0, 0);  // #14
    ev_mte2_v_ready_1.set();  // #119
    ev_mte2_v_ready_1.wait();  // #120
    SetMaskCount();  // #15
    SetVectorMask(5280);  // #15
    vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #15
    SetMaskNorm();  // #15
    ResetMask();  // #15
    const Tensor<float, Position::UB> view = square;  // #16
    SetMaskCount();  // #17
    SetVectorMask(5280);  // #17
    vconv_bf162f32(view.ptr(), other.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #17
    SetMaskNorm();  // #17
    ResetMask();  // #17
    const Tensor<float, Position::UB> view_1 = square;  // #18
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #19
    SetMaskCount();  // #19
    SetVectorMask(5280);  // #19
    vadd(value.ptr(), value.ptr(), view_1.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #19
    SetMaskNorm();  // #19
    ResetMask();  // #19
    ev_mte3_v_valid_1.wait();  // #128
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #20
    SetMaskCount();  // #20
    SetVectorMask(5280);  // #20
    vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #20
    SetMaskNorm();  // #20
    ResetMask();  // #20
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #21
    SetMaskCount();  // #21
    SetVectorMask(5280);  // #21
    vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #21
    SetMaskNorm();  // #21
    ResetMask();  // #21
    SetMaskCount();  // #22
    SetVectorMask(5280);  // #22
    vconv_bf162f32(coeff.ptr(), weight_bf16.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #22
    SetMaskNorm();  // #22
    ResetMask();  // #22
    const Tensor<float, Position::UB> view_2 = square[5280];  // #23
    SetMaskCount();  // #24
    SetVectorMask(32);  // #24
    vector_dup(view_2.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #24
    SetMaskNorm();  // #24
    ResetMask();  // #24
    const Tensor<float, Position::UB> view_3 = square;  // #25
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #26
    SetMaskCount();  // #26
    SetVectorMask(5280);  // #26
    vmul(view_3.ptr(), value.ptr(), value.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #26
    SetMaskNorm();  // #26
    ResetMask();  // #26
    vector_dup(partial.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #27
    vector_dup(pair.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #28
    vector_dup(total.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #29
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #30
    SetVectorMaskByCount(64);  // #30
    vcadd(partial.ptr(), square.ptr(), (uint8_t)(83), 1, 1, 8, 0);  // #30
    ResetMask();  // #30
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #31
    SetVectorMaskByCount(64);  // #31
    vcadd(pair.ptr(), partial.ptr(), (uint8_t)(2), 1, 1, 8, 0);  // #31
    ResetMask();  // #31
    const Tensor<float, Position::UB> view_4 = total;  // #32
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #33
    SetVectorMaskByCount(2);  // #33
    vcadd(view_4.ptr(), pair.ptr(), (uint8_t)(1), 1, 1, 0, 0);  // #33
    ResetMask();  // #33
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #34
    SetMaskCount();  // #34
    SetVectorMask(8);  // #34
    vmuls(total.ptr(), total.ptr(), (float)(0.0001893939393939394f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #34
    SetMaskNorm();  // #34
    ResetMask();  // #34
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #35
    SetMaskCount();  // #35
    SetVectorMask(8);  // #35
    vadds(total.ptr(), total.ptr(), (float)(1e-06f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #35
    SetMaskNorm();  // #35
    ResetMask();  // #35
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #36
    SetMaskCount();  // #36
    SetVectorMask(8);  // #36
    vrsqrt(pair.ptr(), total.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #36
    SetMaskNorm();  // #36
    ResetMask();  // #36
    const Tensor<float, Position::UB> view_5 = block;  // #37
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #38
    SetMaskCount();  // #38
    SetVectorMask(8);  // #38
    vmul(view_5.ptr(), pair.ptr(), pair.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #38
    SetMaskNorm();  // #38
    ResetMask();  // #38
    const Tensor<float, Position::UB> view_6 = block;  // #39
    const Tensor<float, Position::UB> view_7 = block;  // #40
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #41
    SetMaskCount();  // #41
    SetVectorMask(8);  // #41
    vmul(view_6.ptr(), view_7.ptr(), total.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #41
    SetMaskNorm();  // #41
    ResetMask();  // #41
    const Tensor<float, Position::UB> view_8 = block;  // #42
    const Tensor<float, Position::UB> view_9 = block;  // #43
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #44
    SetMaskCount();  // #44
    SetVectorMask(8);  // #44
    vmuls(view_8.ptr(), view_9.ptr(), (float)(-0.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #44
    SetMaskNorm();  // #44
    ResetMask();  // #44
    const Tensor<float, Position::UB> view_10 = block;  // #45
    const Tensor<float, Position::UB> view_11 = block;  // #46
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #47
    SetMaskCount();  // #47
    SetVectorMask(8);  // #47
    vadds(view_10.ptr(), view_11.ptr(), (float)(1.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #47
    SetMaskNorm();  // #47
    ResetMask();  // #47
    const Tensor<float, Position::UB> view_12 = block;  // #48
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #49
    SetMaskCount();  // #49
    SetVectorMask(8);  // #49
    vmul(total.ptr(), pair.ptr(), view_12.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #49
    SetMaskNorm();  // #49
    ResetMask();  // #49
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #50
    ResetMask();  // #50
    vbrcb((__ubuf__ uint32_t*)(block.ptr()), (__ubuf__ uint32_t*)(total.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #50
    const Tensor<float, Position::UB> view_13 = block;  // #51
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #52
    ResetMask();  // #52
    vbrcb((__ubuf__ uint32_t*)(scale.ptr()), (__ubuf__ uint32_t*)(view_13.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #52
    const Tensor<float, Position::UB> view_14 = value;  // #53
    const Tensor<float, Position::UB> view_15 = value;  // #54
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #55
    vmul(view_14.ptr(), view_15.ptr(), scale.ptr(), (uint8_t)(82), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #55
    const Tensor<float, Position::UB> view_16 = value[5248];  // #56
    const Tensor<float, Position::UB> view_17 = value[5248];  // #57
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #58
    SetVectorMaskByCount(32);  // #58
    vmul(view_16.ptr(), view_17.ptr(), scale.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)1);  // #58
    ResetMask();  // #58
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #59
    SetMaskCount();  // #59
    SetVectorMask(5280);  // #59
    vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #59
    SetMaskNorm();  // #59
    ResetMask();  // #59
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #60
    SetMaskCount();  // #60
    SetVectorMask(5280);  // #60
    vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #60
    SetMaskNorm();  // #60
    ResetMask();  // #60
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #61
    SetMaskCount();  // #61
    SetVectorMask(5280);  // #61
    vmul(value.ptr(), value.ptr(), coeff.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #61
    SetMaskNorm();  // #61
    ResetMask();  // #61
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #62
    SetMaskCount();  // #62
    SetVectorMask(5280);  // #62
    vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #62
    SetMaskNorm();  // #62
    ResetMask();  // #62
    ev_mte2_mte3_ready_1.set();  // #113
    ev_mte2_mte3_ready_1.wait();  // #114
    ev_v_mte3_ready_1.set();  // #129
    ev_v_mte3_ready_1.wait();  // #130
    ub_to_gm_pad(intermediate, data, 1, 10560, 0, 0);  // #63
    ev_v_mte2_valid_1.set();  // #121
    ev_v_mte2_valid_1.wait();  // #122
    gm_to_ub_pad(weight_bf16, second_weight, 1, 10560, 0, 0);  // #64
    ev_mte2_v_ready_1.set();  // #123
    ev_mte2_v_ready_1.wait();  // #124
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #65
    SetMaskCount();  // #65
    SetVectorMask(5280);  // #65
    vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #65
    SetMaskNorm();  // #65
    ResetMask();  // #65
    SetMaskCount();  // #66
    SetVectorMask(5280);  // #66
    vconv_bf162f32(coeff.ptr(), weight_bf16.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #66
    SetMaskNorm();  // #66
    ResetMask();  // #66
    const Tensor<float, Position::UB> view_18 = square[5280];  // #67
    SetMaskCount();  // #68
    SetVectorMask(32);  // #68
    vector_dup(view_18.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #68
    SetMaskNorm();  // #68
    ResetMask();  // #68
    const Tensor<float, Position::UB> view_19 = square;  // #69
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #70
    SetMaskCount();  // #70
    SetVectorMask(5280);  // #70
    vmul(view_19.ptr(), value.ptr(), value.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #70
    SetMaskNorm();  // #70
    ResetMask();  // #70
    vector_dup(partial.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #71
    vector_dup(pair.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #72
    vector_dup(total.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #73
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #74
    SetVectorMaskByCount(64);  // #74
    vcadd(partial.ptr(), square.ptr(), (uint8_t)(83), 1, 1, 8, 0);  // #74
    ResetMask();  // #74
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #75
    SetVectorMaskByCount(64);  // #75
    vcadd(pair.ptr(), partial.ptr(), (uint8_t)(2), 1, 1, 8, 0);  // #75
    ResetMask();  // #75
    const Tensor<float, Position::UB> view_20 = total;  // #76
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #77
    SetVectorMaskByCount(2);  // #77
    vcadd(view_20.ptr(), pair.ptr(), (uint8_t)(1), 1, 1, 0, 0);  // #77
    ResetMask();  // #77
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #78
    SetMaskCount();  // #78
    SetVectorMask(8);  // #78
    vmuls(total.ptr(), total.ptr(), (float)(0.0001893939393939394f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #78
    SetMaskNorm();  // #78
    ResetMask();  // #78
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #79
    SetMaskCount();  // #79
    SetVectorMask(8);  // #79
    vadds(total.ptr(), total.ptr(), (float)(1e-06f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #79
    SetMaskNorm();  // #79
    ResetMask();  // #79
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #80
    SetMaskCount();  // #80
    SetVectorMask(8);  // #80
    vrsqrt(pair.ptr(), total.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #80
    SetMaskNorm();  // #80
    ResetMask();  // #80
    const Tensor<float, Position::UB> view_21 = block;  // #81
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #82
    SetMaskCount();  // #82
    SetVectorMask(8);  // #82
    vmul(view_21.ptr(), pair.ptr(), pair.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #82
    SetMaskNorm();  // #82
    ResetMask();  // #82
    const Tensor<float, Position::UB> view_22 = block;  // #83
    const Tensor<float, Position::UB> view_23 = block;  // #84
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #85
    SetMaskCount();  // #85
    SetVectorMask(8);  // #85
    vmul(view_22.ptr(), view_23.ptr(), total.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #85
    SetMaskNorm();  // #85
    ResetMask();  // #85
    const Tensor<float, Position::UB> view_24 = block;  // #86
    const Tensor<float, Position::UB> view_25 = block;  // #87
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #88
    SetMaskCount();  // #88
    SetVectorMask(8);  // #88
    vmuls(view_24.ptr(), view_25.ptr(), (float)(-0.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #88
    SetMaskNorm();  // #88
    ResetMask();  // #88
    const Tensor<float, Position::UB> view_26 = block;  // #89
    const Tensor<float, Position::UB> view_27 = block;  // #90
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #91
    SetMaskCount();  // #91
    SetVectorMask(8);  // #91
    vadds(view_26.ptr(), view_27.ptr(), (float)(1.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #91
    SetMaskNorm();  // #91
    ResetMask();  // #91
    const Tensor<float, Position::UB> view_28 = block;  // #92
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #93
    SetMaskCount();  // #93
    SetVectorMask(8);  // #93
    vmul(total.ptr(), pair.ptr(), view_28.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #93
    SetMaskNorm();  // #93
    ResetMask();  // #93
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #94
    ResetMask();  // #94
    vbrcb((__ubuf__ uint32_t*)(block.ptr()), (__ubuf__ uint32_t*)(total.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #94
    const Tensor<float, Position::UB> view_29 = block;  // #95
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #96
    ResetMask();  // #96
    vbrcb((__ubuf__ uint32_t*)(scale.ptr()), (__ubuf__ uint32_t*)(view_29.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #96
    const Tensor<float, Position::UB> view_30 = value;  // #97
    const Tensor<float, Position::UB> view_31 = value;  // #98
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #99
    vmul(view_30.ptr(), view_31.ptr(), scale.ptr(), (uint8_t)(82), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #99
    const Tensor<float, Position::UB> view_32 = value[5248];  // #100
    const Tensor<float, Position::UB> view_33 = value[5248];  // #101
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #102
    SetVectorMaskByCount(32);  // #102
    vmul(view_32.ptr(), view_33.ptr(), scale.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)1);  // #102
    ResetMask();  // #102
    ev_mte3_v_valid_1.set();  // #131
    ev_mte3_v_valid_1.wait();  // #132
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #103
    SetMaskCount();  // #103
    SetVectorMask(5280);  // #103
    vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #103
    SetMaskNorm();  // #103
    ResetMask();  // #103
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #104
    SetMaskCount();  // #104
    SetVectorMask(5280);  // #104
    vconv_bf162f32(value.ptr(), data.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #104
    SetMaskNorm();  // #104
    ResetMask();  // #104
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #105
    SetMaskCount();  // #105
    SetVectorMask(5280);  // #105
    vmul(value.ptr(), value.ptr(), coeff.ptr(), (uint8_t)(83), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #105
    SetMaskNorm();  // #105
    ResetMask();  // #105
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #106
    SetMaskCount();  // #106
    SetVectorMask(5280);  // #106
    vconv_f322bf16r(data.ptr(), value.ptr(), (uint8_t)(83), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #106
    SetMaskNorm();  // #106
    ResetMask();  // #106
    ev_v_mte3_ready_1.set();  // #133
    ev_v_mte3_ready_1.wait();  // #134
    ub_to_gm_pad(out, data, 1, 10560, 0, 0);  // #107
    ev_mte3_mte2_valid_1.set();  // #115
    ev_v_mte2_valid_1.set();  // #125
    ev_mte3_v_valid_1.set();  // #135
    return;  // #109
}
