// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor for the Huginn-0125 16- and 32-row attention output projections.

#include <type_traits>
#include "tensorutils_cce.h"

using namespace ascrip;
__aicore__ inline void huginn_loopmax_attn_out_16_cube(GM_ADDR x_, GM_ADDR weight_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #102
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #103
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #108
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #109
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #118
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #119
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_mte2_mte1_ready_2;  // guards rhs #124
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #125
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #51
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #52
    int32_t _l0acnt = 0;  // #54
    int32_t _l0bcnt = 0;  // #55
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(33792), (uint64_t)(202752));  // #2
    const Buff<float, Position::L0C, 3> acc((uint64_t)(0), (uint64_t)(6144));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 55) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 55) / 20;  // #7 #8 #9
    ev_fix_m_valid_1.wait();  // #104
    for (int32_t chunk = 0; chunk < 5; chunk += 1) {  // #47
        const int32_t begin = chunk * 1056;  // #10
        const GMTensor<bfloat16_t> view = x[begin];  // #13
        ev_mte1_mte2_valid_1.wait();  // #120
        gm_to_l1_nd2nz(lhs, view, 16, 1056, 16, 5280);  // #14
        ev_mte2_mte1_ready_1.set();  // #121
        ev_mte2_mte1_ready_1.wait();  // #122
        for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #46
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile));  // #16 #17 #18 #19 #20
            const int32_t row = (chunk * 55) + tile;  // #21 #22
            const GMTensor<bfloat16_t> view_1 = weight[(row * 101376)];  // #25
            ev_mte1_mte2_valid_2.wait();  // #126
            gm_to_l1(slot, GMTensor<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uint64_t>(view_1.ptr()) + (1ULL << 44))), 1, 6336, 0, 0);  // #26
            const Tensor<float, Position::L0C> slot_1 = acc.get((tile - first_tile));  // #27 #28
            ev_mte2_mte1_ready_2.set();  // #127
            ev_mte2_mte1_ready_2.wait();  // #128
            if (chunk != 0) {  // #29 #50
                for (int32_t _subk = 0; _subk < 1056; _subk += 96) {  // #77
                    const int32_t min_1 = Min(1056 - _subk, 96);  // #57 #58
                    const int32_t idiv_1 = min_1 + 15;  // #130
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #59
                    const int32_t mul_4 = ceil_div_1 * 16;  // #60
                    const int32_t idiv_2 = min_1 + 15;  // #131
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #61
                    const int32_t mul_5 = ceil_div_2 * 16;  // #62
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #63
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #64
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #65
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #66
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = lhs[(((_subk / 16) * 256) + (_subk % 16))];  // #67
                    ev_m_mte1_valid_1.wait();  // #110
                    l1_to_l0<false>(l0a_view, lhs_tile, 16, 1056, 16, mul_4);  // #68
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk / 16) * 1536) + (_subk % 16))];  // #69
                    l1_to_l0<false>(l0b_view, slot_tile, 96, 1056, 96, mul_5);  // #70
                    ev_mte1_m_ready_1.set();  // #111
                    ev_mte1_m_ready_1.wait();  // #112
                    mmad(slot_1, l0a_view, l0b_view, 16, 96, min_1, false);  // #71
                    PipeBarrier<PIPE_M>();  // #72
                    _l0acnt = _l0acnt + 1;  // #73 #74
                    _l0bcnt = _l0bcnt + 1;  // #75 #76
                    ev_m_mte1_valid_1.set();  // #116
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 1056; _subk_1 += 96) {  // #101
                    const int32_t min_2 = Min(1056 - _subk_1, 96);  // #78 #79
                    const int32_t idiv_3 = min_2 + 15;  // #132
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #80
                    const int32_t mul_6 = ceil_div_3 * 16;  // #81
                    const int32_t idiv_4 = min_2 + 15;  // #133
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #82
                    const int32_t mul_7 = ceil_div_4 * 16;  // #83
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #84
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #85
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #86
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #87
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = lhs[(((_subk_1 / 16) * 256) + (_subk_1 % 16))];  // #88
                    ev_m_mte1_valid_1.wait();  // #113
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 16, 1056, 16, mul_6);  // #89
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk_1 / 16) * 1536) + (_subk_1 % 16))];  // #90
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 96, 1056, 96, mul_7);  // #91
                    const bool _subk_1_is0 = _subk_1 == 0;  // #92
                    ev_mte1_m_ready_1.set();  // #114
                    ev_mte1_m_ready_1.wait();  // #115
                    if (_subk_1_is0) {  // #95
                        mmad(slot_1, l0a_view_1, l0b_view_1, 16, 96, min_2, true);  // #93
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 16, 96, min_2, false);  // #94
                    }
                    PipeBarrier<PIPE_M>();  // #96
                    _l0acnt = _l0acnt + 1;  // #97 #98
                    _l0bcnt = _l0bcnt + 1;  // #99 #100
                    ev_m_mte1_valid_1.set();  // #117
                }
            }
            ev_mte1_mte2_valid_2.set();  // #129
        }
        ev_mte1_mte2_valid_1.set();  // #123
    }
    ev_m_fix_ready_1.set();  // #105
    ev_m_fix_ready_1.wait();  // #106
    for (int32_t tile_1 = first_tile; tile_1 < last_tile; tile_1 += 1) {  // #48
        const int32_t col_1 = tile_1 * 96;  // #35
        const GMTensor<bfloat16_t> view_2 = out[col_1];  // #38
        const Tensor<float, Position::L0C> slot_2 = acc.get((tile_1 - first_tile));  // #39 #40
        l0c_to_gm_nz2nd(view_2, slot_2, 16, 96, 5280, 16, false, 0.0f, 0, false, false);  // #41
    }
    ev_fix_m_valid_1.set();  // #107
    return;  // #45
}

extern "C" __global__ __aicore__ void huginn_loopmax_attn_out_16_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn_loopmax_attn_out_16_cube(x, weight, out, nullptr);
}

__aicore__ inline void huginn_loopmax_attn_out_32_cube(GM_ADDR x_, GM_ADDR weight_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #102
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #103
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #108
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #109
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #118
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #119
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_mte2_mte1_ready_2;  // guards rhs #124
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #125
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #51
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #52
    int32_t _l0acnt = 0;  // #54
    int32_t _l0bcnt = 0;  // #55
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(67584), (uint64_t)(202752));  // #2
    const Buff<float, Position::L0C, 3> acc((uint64_t)(0), (uint64_t)(12288));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 55) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 55) / 20;  // #7 #8 #9
    ev_fix_m_valid_1.wait();  // #104
    for (int32_t chunk = 0; chunk < 5; chunk += 1) {  // #47
        const int32_t begin = chunk * 1056;  // #10
        const GMTensor<bfloat16_t> view = x[begin];  // #13
        ev_mte1_mte2_valid_1.wait();  // #120
        gm_to_l1_nd2nz(lhs, view, 32, 1056, 32, 5280);  // #14
        ev_mte2_mte1_ready_1.set();  // #121
        ev_mte2_mte1_ready_1.wait();  // #122
        for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #46
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile));  // #16 #17 #18 #19 #20
            const int32_t row = (chunk * 55) + tile;  // #21 #22
            const GMTensor<bfloat16_t> view_1 = weight[(row * 101376)];  // #25
            ev_mte1_mte2_valid_2.wait();  // #126
            gm_to_l1(slot, GMTensor<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uint64_t>(view_1.ptr()) + (1ULL << 44))), 1, 6336, 0, 0);  // #26
            const Tensor<float, Position::L0C> slot_1 = acc.get((tile - first_tile));  // #27 #28
            ev_mte2_mte1_ready_2.set();  // #127
            ev_mte2_mte1_ready_2.wait();  // #128
            if (chunk != 0) {  // #29 #50
                for (int32_t _subk = 0; _subk < 1056; _subk += 96) {  // #77
                    const int32_t min_1 = Min(1056 - _subk, 96);  // #57 #58
                    const int32_t idiv_1 = min_1 + 15;  // #130
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #59
                    const int32_t mul_4 = ceil_div_1 * 16;  // #60
                    const int32_t idiv_2 = min_1 + 15;  // #131
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #61
                    const int32_t mul_5 = ceil_div_2 * 16;  // #62
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #63
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #64
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #65
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #66
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = lhs[(((_subk / 16) * 512) + (_subk % 16))];  // #67
                    ev_m_mte1_valid_1.wait();  // #110
                    l1_to_l0<false>(l0a_view, lhs_tile, 32, 1056, 32, mul_4);  // #68
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk / 16) * 1536) + (_subk % 16))];  // #69
                    l1_to_l0<false>(l0b_view, slot_tile, 96, 1056, 96, mul_5);  // #70
                    ev_mte1_m_ready_1.set();  // #111
                    ev_mte1_m_ready_1.wait();  // #112
                    mmad(slot_1, l0a_view, l0b_view, 32, 96, min_1, false);  // #71
                    PipeBarrier<PIPE_M>();  // #72
                    _l0acnt = _l0acnt + 1;  // #73 #74
                    _l0bcnt = _l0bcnt + 1;  // #75 #76
                    ev_m_mte1_valid_1.set();  // #116
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 1056; _subk_1 += 96) {  // #101
                    const int32_t min_2 = Min(1056 - _subk_1, 96);  // #78 #79
                    const int32_t idiv_3 = min_2 + 15;  // #132
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #80
                    const int32_t mul_6 = ceil_div_3 * 16;  // #81
                    const int32_t idiv_4 = min_2 + 15;  // #133
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #82
                    const int32_t mul_7 = ceil_div_4 * 16;  // #83
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #84
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #85
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #86
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #87
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = lhs[(((_subk_1 / 16) * 512) + (_subk_1 % 16))];  // #88
                    ev_m_mte1_valid_1.wait();  // #113
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 32, 1056, 32, mul_6);  // #89
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk_1 / 16) * 1536) + (_subk_1 % 16))];  // #90
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 96, 1056, 96, mul_7);  // #91
                    const bool _subk_1_is0 = _subk_1 == 0;  // #92
                    ev_mte1_m_ready_1.set();  // #114
                    ev_mte1_m_ready_1.wait();  // #115
                    if (_subk_1_is0) {  // #95
                        mmad(slot_1, l0a_view_1, l0b_view_1, 32, 96, min_2, true);  // #93
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 32, 96, min_2, false);  // #94
                    }
                    PipeBarrier<PIPE_M>();  // #96
                    _l0acnt = _l0acnt + 1;  // #97 #98
                    _l0bcnt = _l0bcnt + 1;  // #99 #100
                    ev_m_mte1_valid_1.set();  // #117
                }
            }
            ev_mte1_mte2_valid_2.set();  // #129
        }
        ev_mte1_mte2_valid_1.set();  // #123
    }
    ev_m_fix_ready_1.set();  // #105
    ev_m_fix_ready_1.wait();  // #106
    for (int32_t tile_1 = first_tile; tile_1 < last_tile; tile_1 += 1) {  // #48
        const int32_t col_1 = tile_1 * 96;  // #35
        const GMTensor<bfloat16_t> view_2 = out[col_1];  // #38
        const Tensor<float, Position::L0C> slot_2 = acc.get((tile_1 - first_tile));  // #39 #40
        l0c_to_gm_nz2nd(view_2, slot_2, 32, 96, 5280, 32, false, 0.0f, 0, false, false);  // #41
    }
    ev_fix_m_valid_1.set();  // #107
    return;  // #45
}

extern "C" __global__ __aicore__ void huginn_loopmax_attn_out_32_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn_loopmax_attn_out_32_cube(x, weight, out, nullptr);
}
