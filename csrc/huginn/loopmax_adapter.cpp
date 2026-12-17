// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor for the Huginn-0125 16- and 32-row recurrent adapter.

#include <type_traits>
#include "tensorutils_cce.h"

using namespace ascrip;
__aicore__ inline void huginn_loopmax_adapter_16_cube(GM_ADDR state_, GM_ADDR embedded_, GM_ADDR weight_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> state((__gm__ bfloat16_t*)state_);
    GMTensor<bfloat16_t> embedded((__gm__ bfloat16_t*)embedded_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #109
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #110
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #115
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #116
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #125
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #126
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_mte2_mte1_ready_2;  // guards rhs #131
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #132
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #58
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #59
    int32_t _l0acnt = 0;  // #61
    int32_t _l0bcnt = 0;  // #62
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(33792), (uint64_t)(202752));  // #2
    const Buff<float, Position::L0C, 3> acc((uint64_t)(0), (uint64_t)(6144));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 55) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 55) / 20;  // #7 #8 #9
    ev_fix_m_valid_1.wait();  // #111
    for (int32_t chunk = 0; chunk < 10; chunk += 1) {  // #54
        const int32_t begin = chunk * 1056;  // #10
        ev_mte1_mte2_valid_1.wait();  // #127
        if (chunk < 5) {  // #12 #21
            const GMTensor<bfloat16_t> view = state[begin];  // #14
            gm_to_l1_nd2nz(lhs, view, 16, 1056, 16, 5280);  // #15
        } else {
            const int32_t sub_1 = begin + -5280;  // #16
            const GMTensor<bfloat16_t> view_1 = embedded[sub_1];  // #19
            gm_to_l1_nd2nz(lhs, view_1, 16, 1056, 16, 5280);  // #20
        }
        ev_mte2_mte1_ready_1.set();  // #128
        ev_mte2_mte1_ready_1.wait();  // #129
        for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #53
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile));  // #23 #24 #25 #26 #27
            const int32_t row = (chunk * 55) + tile;  // #28 #29
            const GMTensor<bfloat16_t> view_2 = weight[(row * 101376)];  // #32
            ev_mte1_mte2_valid_2.wait();  // #133
            gm_to_l1(slot, GMTensor<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uint64_t>(view_2.ptr()) + (1ULL << 44))), 1, 6336, 0, 0);  // #33
            const Tensor<float, Position::L0C> slot_1 = acc.get((tile - first_tile));  // #34 #35
            ev_mte2_mte1_ready_2.set();  // #134
            ev_mte2_mte1_ready_2.wait();  // #135
            if (chunk != 0) {  // #36 #57
                for (int32_t _subk = 0; _subk < 1056; _subk += 96) {  // #84
                    const int32_t min_1 = Min(1056 - _subk, 96);  // #64 #65
                    const int32_t idiv_1 = min_1 + 15;  // #137
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #66
                    const int32_t mul_4 = ceil_div_1 * 16;  // #67
                    const int32_t idiv_2 = min_1 + 15;  // #138
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #68
                    const int32_t mul_5 = ceil_div_2 * 16;  // #69
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #70
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #71
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #72
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #73
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = lhs[(((_subk / 16) * 256) + (_subk % 16))];  // #74
                    ev_m_mte1_valid_1.wait();  // #117
                    l1_to_l0<false>(l0a_view, lhs_tile, 16, 1056, 16, mul_4);  // #75
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk / 16) * 1536) + (_subk % 16))];  // #76
                    l1_to_l0<false>(l0b_view, slot_tile, 96, 1056, 96, mul_5);  // #77
                    ev_mte1_m_ready_1.set();  // #118
                    ev_mte1_m_ready_1.wait();  // #119
                    mmad(slot_1, l0a_view, l0b_view, 16, 96, min_1, false);  // #78
                    PipeBarrier<PIPE_M>();  // #79
                    _l0acnt = _l0acnt + 1;  // #80 #81
                    _l0bcnt = _l0bcnt + 1;  // #82 #83
                    ev_m_mte1_valid_1.set();  // #123
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 1056; _subk_1 += 96) {  // #108
                    const int32_t min_2 = Min(1056 - _subk_1, 96);  // #85 #86
                    const int32_t idiv_3 = min_2 + 15;  // #139
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #87
                    const int32_t mul_6 = ceil_div_3 * 16;  // #88
                    const int32_t idiv_4 = min_2 + 15;  // #140
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #89
                    const int32_t mul_7 = ceil_div_4 * 16;  // #90
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #91
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #92
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #93
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #94
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = lhs[(((_subk_1 / 16) * 256) + (_subk_1 % 16))];  // #95
                    ev_m_mte1_valid_1.wait();  // #120
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 16, 1056, 16, mul_6);  // #96
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk_1 / 16) * 1536) + (_subk_1 % 16))];  // #97
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 96, 1056, 96, mul_7);  // #98
                    const bool _subk_1_is0 = _subk_1 == 0;  // #99
                    ev_mte1_m_ready_1.set();  // #121
                    ev_mte1_m_ready_1.wait();  // #122
                    if (_subk_1_is0) {  // #102
                        mmad(slot_1, l0a_view_1, l0b_view_1, 16, 96, min_2, true);  // #100
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 16, 96, min_2, false);  // #101
                    }
                    PipeBarrier<PIPE_M>();  // #103
                    _l0acnt = _l0acnt + 1;  // #104 #105
                    _l0bcnt = _l0bcnt + 1;  // #106 #107
                    ev_m_mte1_valid_1.set();  // #124
                }
            }
            ev_mte1_mte2_valid_2.set();  // #136
        }
        ev_mte1_mte2_valid_1.set();  // #130
    }
    ev_m_fix_ready_1.set();  // #112
    ev_m_fix_ready_1.wait();  // #113
    for (int32_t tile_1 = first_tile; tile_1 < last_tile; tile_1 += 1) {  // #55
        const int32_t col_1 = tile_1 * 96;  // #42
        const GMTensor<bfloat16_t> view_3 = out[col_1];  // #45
        const Tensor<float, Position::L0C> slot_2 = acc.get((tile_1 - first_tile));  // #46 #47
        l0c_to_gm_nz2nd(view_3, slot_2, 16, 96, 5280, 16, false, 0.0f, 0, false, false);  // #48
    }
    ev_fix_m_valid_1.set();  // #114
    return;  // #52
}

extern "C" __global__ __aicore__ void huginn_loopmax_adapter_16_direct(GM_ADDR x, GM_ADDR embedded, GM_ADDR weight, GM_ADDR out)
{
    huginn_loopmax_adapter_16_cube(x, embedded, weight, out, nullptr);
}

__aicore__ inline void huginn_loopmax_adapter_32_cube(GM_ADDR state_, GM_ADDR embedded_, GM_ADDR weight_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> state((__gm__ bfloat16_t*)state_);
    GMTensor<bfloat16_t> embedded((__gm__ bfloat16_t*)embedded_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards acc #109
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards acc #110
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #115
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #116
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards lhs #125
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards lhs #126
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_mte2_mte1_ready_2;  // guards rhs #131
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> ev_mte1_mte2_valid_2;  // guards rhs #132
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #58
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #59
    int32_t _l0acnt = 0;  // #61
    int32_t _l0bcnt = 0;  // #62
    const Tensor<bfloat16_t, Position::L1> lhs((uint64_t)(0));  // #1
    const Buff<bfloat16_t, Position::L1, 2> rhs((uint64_t)(67584), (uint64_t)(202752));  // #2
    const Buff<float, Position::L0C, 3> acc((uint64_t)(0), (uint64_t)(12288));  // #3
    const int32_t core = GetCubeIdx();  // #4
    const int32_t first_tile = (core * 55) / 20;  // #5 #6
    const int32_t last_tile = ((core + 1) * 55) / 20;  // #7 #8 #9
    ev_fix_m_valid_1.wait();  // #111
    for (int32_t chunk = 0; chunk < 10; chunk += 1) {  // #54
        const int32_t begin = chunk * 1056;  // #10
        ev_mte1_mte2_valid_1.wait();  // #127
        if (chunk < 5) {  // #12 #21
            const GMTensor<bfloat16_t> view = state[begin];  // #14
            gm_to_l1_nd2nz(lhs, view, 32, 1056, 32, 5280);  // #15
        } else {
            const int32_t sub_1 = begin + -5280;  // #16
            const GMTensor<bfloat16_t> view_1 = embedded[sub_1];  // #19
            gm_to_l1_nd2nz(lhs, view_1, 32, 1056, 32, 5280);  // #20
        }
        ev_mte2_mte1_ready_1.set();  // #128
        ev_mte2_mte1_ready_1.wait();  // #129
        for (int32_t tile = first_tile; tile < last_tile; tile += 1) {  // #53
            const Tensor<bfloat16_t, Position::L1> slot = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile));  // #23 #24 #25 #26 #27
            const int32_t row = (chunk * 55) + tile;  // #28 #29
            const GMTensor<bfloat16_t> view_2 = weight[(row * 101376)];  // #32
            ev_mte1_mte2_valid_2.wait();  // #133
            gm_to_l1(slot, GMTensor<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uint64_t>(view_2.ptr()) + (1ULL << 44))), 1, 6336, 0, 0);  // #33
            const Tensor<float, Position::L0C> slot_1 = acc.get((tile - first_tile));  // #34 #35
            ev_mte2_mte1_ready_2.set();  // #134
            ev_mte2_mte1_ready_2.wait();  // #135
            if (chunk != 0) {  // #36 #57
                for (int32_t _subk = 0; _subk < 1056; _subk += 96) {  // #84
                    const int32_t min_1 = Min(1056 - _subk, 96);  // #64 #65
                    const int32_t idiv_1 = min_1 + 15;  // #137
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #66
                    const int32_t mul_4 = ceil_div_1 * 16;  // #67
                    const int32_t idiv_2 = min_1 + 15;  // #138
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #68
                    const int32_t mul_5 = ceil_div_2 * 16;  // #69
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #70
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #71
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #72
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #73
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = lhs[(((_subk / 16) * 512) + (_subk % 16))];  // #74
                    ev_m_mte1_valid_1.wait();  // #117
                    l1_to_l0<false>(l0a_view, lhs_tile, 32, 1056, 32, mul_4);  // #75
                    const Tensor<bfloat16_t, Position::L1> slot_tile = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk / 16) * 1536) + (_subk % 16))];  // #76
                    l1_to_l0<false>(l0b_view, slot_tile, 96, 1056, 96, mul_5);  // #77
                    ev_mte1_m_ready_1.set();  // #118
                    ev_mte1_m_ready_1.wait();  // #119
                    mmad(slot_1, l0a_view, l0b_view, 32, 96, min_1, false);  // #78
                    PipeBarrier<PIPE_M>();  // #79
                    _l0acnt = _l0acnt + 1;  // #80 #81
                    _l0bcnt = _l0bcnt + 1;  // #82 #83
                    ev_m_mte1_valid_1.set();  // #123
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 1056; _subk_1 += 96) {  // #108
                    const int32_t min_2 = Min(1056 - _subk_1, 96);  // #85 #86
                    const int32_t idiv_3 = min_2 + 15;  // #139
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #87
                    const int32_t mul_6 = ceil_div_3 * 16;  // #88
                    const int32_t idiv_4 = min_2 + 15;  // #140
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #89
                    const int32_t mul_7 = ceil_div_4 * 16;  // #90
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #91
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #92
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #93
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #94
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = lhs[(((_subk_1 / 16) * 512) + (_subk_1 % 16))];  // #95
                    ev_m_mte1_valid_1.wait();  // #120
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 32, 1056, 32, mul_6);  // #96
                    const Tensor<bfloat16_t, Position::L1> slot_tile_1 = rhs.get((((chunk * (last_tile - first_tile)) + tile) - first_tile))[(((_subk_1 / 16) * 1536) + (_subk_1 % 16))];  // #97
                    l1_to_l0<false>(l0b_view_1, slot_tile_1, 96, 1056, 96, mul_7);  // #98
                    const bool _subk_1_is0 = _subk_1 == 0;  // #99
                    ev_mte1_m_ready_1.set();  // #121
                    ev_mte1_m_ready_1.wait();  // #122
                    if (_subk_1_is0) {  // #102
                        mmad(slot_1, l0a_view_1, l0b_view_1, 32, 96, min_2, true);  // #100
                    } else {
                        mmad(slot_1, l0a_view_1, l0b_view_1, 32, 96, min_2, false);  // #101
                    }
                    PipeBarrier<PIPE_M>();  // #103
                    _l0acnt = _l0acnt + 1;  // #104 #105
                    _l0bcnt = _l0bcnt + 1;  // #106 #107
                    ev_m_mte1_valid_1.set();  // #124
                }
            }
            ev_mte1_mte2_valid_2.set();  // #136
        }
        ev_mte1_mte2_valid_1.set();  // #130
    }
    ev_m_fix_ready_1.set();  // #112
    ev_m_fix_ready_1.wait();  // #113
    for (int32_t tile_1 = first_tile; tile_1 < last_tile; tile_1 += 1) {  // #55
        const int32_t col_1 = tile_1 * 96;  // #42
        const GMTensor<bfloat16_t> view_3 = out[col_1];  // #45
        const Tensor<float, Position::L0C> slot_2 = acc.get((tile_1 - first_tile));  // #46 #47
        l0c_to_gm_nz2nd(view_3, slot_2, 32, 96, 5280, 32, false, 0.0f, 0, false, false);  // #48
    }
    ev_fix_m_valid_1.set();  // #114
    return;  // #52
}

extern "C" __global__ __aicore__ void huginn_loopmax_adapter_32_direct(GM_ADDR x, GM_ADDR embedded, GM_ADDR weight, GM_ADDR out)
{
    huginn_loopmax_adapter_32_cube(x, embedded, weight, out, nullptr);
}
