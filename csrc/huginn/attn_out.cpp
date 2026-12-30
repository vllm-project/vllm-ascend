// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.

#include <type_traits>

#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void huginn_gate_up_cube(GM_ADDR x_, GM_ADDR weight_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #96
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #97
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #102
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #103
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #112
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #113
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_2;  // guards rhs #118
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #119
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #43
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #44
    int32_t _l0acnt = 0;  // #46
    int32_t _l0bcnt = 0;  // #47
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(168960), (uint64_t)(168960));  // #2
    const Buff<float, Position::L0C, 2> acc((uint64_t)(0), (uint64_t)(1024));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 330) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 330) / 20;  // #7 #8 #9
    ev_mte1_mte2_valid_1.wait();  // #114
    gm_to_l1_nd2nz(lhs, x, 1, 5280, 1, 5280);  // #10
    ev_mte2_mte1_ready_1.set();  // #115
    ev_mte2_mte1_ready_1.wait();  // #116
    for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #40
        const int32_t col = tile * 16;  // #11
        ev_fix_m_valid_1.wait();  // #98
        for (int32_t chunk = 0; chunk < 1; chunk += 1) {  // #39
            const int32_t begin = chunk * 5280;  // #12
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get((tile + chunk));  // #15 #16
            const GMTensor<bfloat16_t> view = weight[((col * 5280) + begin)];  // #20
            ev_mte1_mte2_valid_2.wait();  // #120
            gm_to_l1_nd2nz(slot, GMTensor<bfloat16_t>((__gm__ bfloat16_t*)((uint64_t)view.ptr() + 17592186044416ULL)), 16, 5280, 16, 5280);  // #21
            const Tensor<float, Position::L0C> slot_1 = acc.get(tile);  // #22
            const Tensor<bfloat16_t, Position::L1> view_1 = lhs[(((begin / 16) * 256) + (begin % 16))];  // #24
            ev_mte2_mte1_ready_2.set();  // #121
            ev_mte2_mte1_ready_2.wait();  // #122
            if (chunk != 0) {  // #25 #42
                for (int32_t _subk = 0; _subk < 5280; _subk += 880) {  // #70
                    const int32_t min_1 = Min(5280 - _subk, 880);  // #49 #50
                    const int32_t idiv_1 = min_1 + 15;  // #124
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #51
                    const int32_t mul_3 = ceil_div_1 * 16;  // #52
                    const int32_t idiv_2 = min_1 + 15;  // #125
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #53
                    const int32_t mul_4 = ceil_div_2 * 16;  // #54
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #55
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #56
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #57
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #58
                    const Tensor<bfloat16_t, Position::L1> view_1_tile = lhs[((((begin + _subk) / 16) * 256) + ((begin + _subk) % 16))];  // #60
                    ev_m_mte1_valid_1.wait();  // #104
                    l1_to_l0<false>(l0a_view, view_1_tile, 1, 5280, 1, mul_3);  // #61 #59
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get((tile + chunk))[(((_subk / 16) * 256) + (_subk % 16))];  // #62
                    l1_to_l0<false>(l0b_view, slot_tile, 16, 5280, 16, mul_4);  // #63
                    ev_mte1_m_ready_1.set();  // #105
                    ev_mte1_m_ready_1.wait();  // #106
                    mmad(slot_1, l0a_view, l0b_view, 1, 16, min_1, false);  // #64
                    PipeBarrier<PIPE_M>();  // #65
                    _l0acnt = _l0acnt + 1;  // #66 #67
                    _l0bcnt = _l0bcnt + 1;  // #68 #69
                    ev_m_mte1_valid_1.set();  // #110
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 5280; _subk_1 += 880) {  // #95
                    const int32_t min_2 = Min(5280 - _subk_1, 880);  // #71 #72
                    const int32_t idiv_3 = min_2 + 15;  // #126
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #73
                    const int32_t mul_5 = ceil_div_3 * 16;  // #74
                    const int32_t idiv_4 = min_2 + 15;  // #127
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #75
                    const int32_t mul_6 = ceil_div_4 * 16;  // #76
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #77
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #78
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #79
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #80
                    const Tensor<bfloat16_t, Position::L1> view_1_tile_1 = lhs[((((begin + _subk_1) / 16) * 256) + ((begin + _subk_1) % 16))];  // #82
                    ev_m_mte1_valid_1.wait();  // #107
                    l1_to_l0<false>(l0a_view_1, view_1_tile_1, 1, 5280, 1, mul_5);  // #83 #81
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get((tile + chunk))[(((_subk_1 / 16) * 256) + (_subk_1 % 16))];  // #84
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 16, 5280, 16, mul_6);  // #85
                    const bool _subk_1_is0 = _subk_1 == 0;  // #86
                    ev_mte1_m_ready_1.set();  // #108
                    ev_mte1_m_ready_1.wait();  // #109
                    if (_subk_1_is0) {  // #89
                        mmad(slot_1, l0a_view_1, l0b_view_1, 1, 16, min_2, true);  // #87
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 1, 16, min_2, false);  // #88
                    }
                    PipeBarrier<PIPE_M>();  // #90
                    _l0acnt = _l0acnt + 1;  // #91 #92
                    _l0bcnt = _l0bcnt + 1;  // #93 #94
                    ev_m_mte1_valid_1.set();  // #111
                }
            }
            ev_mte1_mte2_valid_2.set();  // #123
        }
        const GMTensor<bfloat16_t> view_2 = out[col];  // #31
        const Tensor<float, Position::L0C> slot_2 = acc.get(tile);  // #32
        const Tensor<float, Position::L0C> view_3 = acc.get(tile);  // #33
        ev_m_fix_ready_1.set();  // #99
        ev_m_fix_ready_1.wait();  // #100
        l0c_to_gm_nz2nd(view_2, view_3, 1, 16, 5280, 16, false, 0.0f, 0, false, false);  // #34
        ev_fix_m_valid_1.set();  // #101
    }
    ev_mte1_mte2_valid_1.set();  // #117
    return;  // #38
}


extern "C" __global__ __aicore__ void huginn_attn_out_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn_gate_up_cube(x, weight, out, nullptr);
}
