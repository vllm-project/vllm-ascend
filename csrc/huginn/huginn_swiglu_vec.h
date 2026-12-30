// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.
#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void huginn_swiglu_vec(GM_ADDR gate_up_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> gate_up((__gm__ bfloat16_t*)gate_up_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_MTE3, 0, 0> ev_mte2_mte3_ready_1;  // guards gate #55
    SEvent<PIPE_MTE3, PIPE_MTE2, 1, 0> ev_mte3_mte2_valid_1;  // guards gate #56
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_1;  // guards gate, up #61
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_1;  // guards gate, up #62
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards gate #67
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards gate #68
    const Tensor<bfloat16_t, Position::UB> gate((uint64_t)(0));  // #1
    const Tensor<bfloat16_t, Position::UB> up((uint64_t)(1120));  // #2
    const Tensor<float, Position::UB> value((uint64_t)(2240));  // #3
    const Tensor<float, Position::UB> scale((uint64_t)(4480));  // #4
    const Tensor<float, Position::UB> up_fp32((uint64_t)(6720));  // #5
    const int32_t vec_id = GetVecIdx();  // #6
    const int32_t col = vec_id * 560;  // #7
    const GMTensor<bfloat16_t> view = gate_up[col];  // #10
    ev_mte3_mte2_valid_1.wait();  // #57
    ev_v_mte2_valid_1.wait();  // #63
    gm_to_ub_pad(gate, view, 1, 1120, 70560, 0);  // #11
    const GMTensor<bfloat16_t> view_1 = gate_up[(17920 + col)];  // #12 #16
    gm_to_ub_pad(up, view_1, 1, 1120, 70560, 0);  // #17
    ev_mte2_v_ready_1.set();  // #64
    ev_mte2_v_ready_1.wait();  // #65
    SetMaskCount();  // #18
    SetVectorMask(560);  // #18
    vconv_bf162f32(value.ptr(), gate.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #18
    SetMaskNorm();  // #18
    ResetMask();  // #18
    SetMaskCount();  // #19
    SetVectorMask(560);  // #19
    vconv_bf162f32(up_fp32.ptr(), up.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #19
    SetMaskNorm();  // #19
    ResetMask();  // #19
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #20
    SetMaskCount();  // #20
    SetVectorMask(560);  // #20
    vmuls(scale.ptr(), value.ptr(), (float)(-1.0f), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #20
    SetMaskNorm();  // #20
    ResetMask();  // #20
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #21
    SetMaskCount();  // #21
    SetVectorMask(560);  // #21
    vexp(scale.ptr(), scale.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #21
    SetMaskNorm();  // #21
    ResetMask();  // #21
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #22
    SetMaskCount();  // #22
    SetVectorMask(560);  // #22
    vadds(scale.ptr(), scale.ptr(), (float)(1.0f), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #22
    SetMaskNorm();  // #22
    ResetMask();  // #22
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #23
    SetMaskCount();  // #23
    SetVectorMask(560);  // #23
    vdiv(value.ptr(), value.ptr(), scale.ptr(), (uint8_t)(9), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #23
    SetMaskNorm();  // #23
    ResetMask();  // #23
    ev_mte3_v_valid_1.wait();  // #69
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #24
    SetMaskCount();  // #24
    SetVectorMask(560);  // #24
    vconv_f322bf16r(gate.ptr(), value.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #24
    SetMaskNorm();  // #24
    ResetMask();  // #24
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #25
    SetMaskCount();  // #25
    SetVectorMask(560);  // #25
    vconv_bf162f32(value.ptr(), gate.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #25
    SetMaskNorm();  // #25
    ResetMask();  // #25
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #26
    SetMaskCount();  // #26
    SetVectorMask(560);  // #26
    vmul(value.ptr(), value.ptr(), up_fp32.ptr(), (uint8_t)(9), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #26
    SetMaskNorm();  // #26
    ResetMask();  // #26
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #27
    SetMaskCount();  // #27
    SetVectorMask(560);  // #27
    vconv_f322bf16r(gate.ptr(), value.ptr(), (uint8_t)(9), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #27
    SetMaskNorm();  // #27
    ResetMask();  // #27
    const GMTensor<bfloat16_t> view_2 = out[col];  // #30
    ev_mte2_mte3_ready_1.set();  // #58
    ev_mte2_mte3_ready_1.wait();  // #59
    ev_v_mte3_ready_1.set();  // #70
    ev_v_mte3_ready_1.wait();  // #71
    ub_to_gm_pad(view_2, gate, 1, 1120, 0, 34720);  // #31
    ev_mte3_mte2_valid_1.set();  // #60
    ev_v_mte2_valid_1.set();  // #66
    ev_mte3_v_valid_1.set();  // #72
    return;  // #33
}
