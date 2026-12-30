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
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #99
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #100
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #105
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #106
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #115
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #116
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_mte2_mte1_ready_2;  // guards rhs #121
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #122
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #48
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #49
    int32_t _l0acnt = 0;  // #51
    int32_t _l0bcnt = 0;  // #52
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(57344), (uint64_t)(172032));  // #2
    const Buff<float, Position::L0C, 6> acc((uint64_t)(0), (uint64_t)(3072));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 110) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 110) / 20;  // #7 #8 #9
    ev_fix_m_valid_1.wait();  // #101
    for (int32_t chunk = 0; chunk < 10; chunk += 1) {  // #44
        const int32_t begin = chunk * 1792;  // #10
        const GMTensor<bfloat16_t> view = x[begin];  // #13
        ev_mte1_mte2_valid_1.wait();  // #117
        gm_to_l1_nd2nz(lhs, view, 1, 1792, 1, 17920);  // #14
        ev_mte2_mte1_ready_1.set();  // #118
        ev_mte2_mte1_ready_1.wait();  // #119
        for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #43
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get(tile);  // #16
            const int32_t row = (chunk * 110) + tile;  // #17 #18
            const GMTensor<bfloat16_t> view_1 = weight[(row * 86016)];  // #21
            ev_mte1_mte2_valid_2.wait();  // #123
            gm_to_l1(slot, GMTensor<bfloat16_t>((__gm__ bfloat16_t*)((uint64_t)view_1.ptr() + 17592186044416ULL)), 1, 5376, 0, 0);  // #22
            const Tensor<float, Position::L0C> slot_1 = acc.get((tile - first_tile));  // #23 #24
            ev_mte2_mte1_ready_2.set();  // #124
            ev_mte2_mte1_ready_2.wait();  // #125
            if (chunk != 0) {  // #25 #47
                for (int32_t _subk = 0; _subk < 1792; _subk += 224) {  // #74
                    const int32_t min_1 = Min(1792 - _subk, 224);  // #54 #55
                    const int32_t idiv_1 = min_1 + 15;  // #127
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #56
                    const int32_t mul_3 = ceil_div_1 * 16;  // #57
                    const int32_t idiv_2 = min_1 + 15;  // #128
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #58
                    const int32_t mul_4 = ceil_div_2 * 16;  // #59
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #60
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #61
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #62
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #63
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = lhs[(((_subk / 16) * 256) + (_subk % 16))];  // #64
                    ev_m_mte1_valid_1.wait();  // #107
                    l1_to_l0<false>(l0a_view, lhs_tile, 1, 1792, 1, mul_3);  // #65
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get(tile)[(((_subk / 16) * 768) + (_subk % 16))];  // #66
                    l1_to_l0<false>(l0b_view, slot_tile, 48, 1792, 48, mul_4);  // #67
                    ev_mte1_m_ready_1.set();  // #108
                    ev_mte1_m_ready_1.wait();  // #109
                    mmad(slot_1, l0a_view, l0b_view, 1, 48, min_1, false);  // #68
                    PipeBarrier<PIPE_M>();  // #69
                    _l0acnt = _l0acnt + 1;  // #70 #71
                    _l0bcnt = _l0bcnt + 1;  // #72 #73
                    ev_m_mte1_valid_1.set();  // #113
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 1792; _subk_1 += 224) {  // #98
                    const int32_t min_2 = Min(1792 - _subk_1, 224);  // #75 #76
                    const int32_t idiv_3 = min_2 + 15;  // #129
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #77
                    const int32_t mul_5 = ceil_div_3 * 16;  // #78
                    const int32_t idiv_4 = min_2 + 15;  // #130
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #79
                    const int32_t mul_6 = ceil_div_4 * 16;  // #80
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #81
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #82
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #83
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #84
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = lhs[(((_subk_1 / 16) * 256) + (_subk_1 % 16))];  // #85
                    ev_m_mte1_valid_1.wait();  // #110
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 1, 1792, 1, mul_5);  // #86
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get(tile)[(((_subk_1 / 16) * 768) + (_subk_1 % 16))];  // #87
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 48, 1792, 48, mul_6);  // #88
                    const bool _subk_1_is0 = _subk_1 == 0;  // #89
                    ev_mte1_m_ready_1.set();  // #111
                    ev_mte1_m_ready_1.wait();  // #112
                    if (_subk_1_is0) {  // #92
                        mmad(slot_1, l0a_view_1, l0b_view_1, 1, 48, min_2, true);  // #90
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 1, 48, min_2, false);  // #91
                    }
                    PipeBarrier<PIPE_M>();  // #93
                    _l0acnt = _l0acnt + 1;  // #94 #95
                    _l0bcnt = _l0bcnt + 1;  // #96 #97
                    ev_m_mte1_valid_1.set();  // #114
                }
            }
            ev_mte1_mte2_valid_2.set();  // #126
        }
        ev_mte1_mte2_valid_1.set();  // #120
    }
    ev_m_fix_ready_1.set();  // #102
    ev_m_fix_ready_1.wait();  // #103
    for (int32_t tile_1 = first_tile; tile_1 < last_tile; tile_1 += 1) {  // #45
        const int32_t col_1 = tile_1 * 48;  // #31
        const GMTensor<bfloat16_t> view_2 = out[col_1];  // #34
        const Tensor<float, Position::L0C> slot_2 = acc.get((tile_1 - first_tile));  // #35 #36
        const Tensor<float, Position::L0C> view_3 = acc.get((tile_1 - first_tile));  // #37
        l0c_to_gm_nz2nd(view_2, view_3, 1, 48, 5280, 16, false, 0.0f, 0, false, false);  // #38
    }
    ev_fix_m_valid_1.set();  // #104
    return;  // #42
}


extern "C" __global__ __aicore__ void huginn_mlp_down_nz_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn_gate_up_cube(x, weight, out, nullptr);
}
