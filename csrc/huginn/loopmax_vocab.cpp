// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor for the 16-row Huginn-0125 LoopMax proposal head.

#include <type_traits>
#include "tensorutils_cce.h"

using namespace ascrip;

__aicore__ inline void huginn_vocab_argmax_cube(GM_ADDR x_, GM_ADDR weight_, GM_ADDR lane_ids_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<float> lane_ids((__gm__ float*)lane_ids_);
    GMTensor<float> out((__gm__ float*)out_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards product #226
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards product #227
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_mte1_m_ready_1;  // guards _l0a, _l0b #232
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_m_mte1_valid_1;  // guards _l0a, _l0b #233
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards left, right #242
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards left, right #243
    const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #170
    const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #171
    int32_t _l0acnt = 0;  // #173
    int32_t _l0bcnt = 0;  // #174
    const Buff<bfloat16_t, Position::L1, 2> left((uint64_t)(0), (uint64_t)(15360));  // #1
    const Buff<bfloat16_t, Position::L1, 2> right((uint64_t)(30720), (uint64_t)(245760));  // #2
    const Tensor<float, Position::L0C> product((uint64_t)(0));  // #3
    const GMTensor<bfloat16_t> bridge((__gm__ bfloat16_t*)(workspace + (0)));  // #8 #4 #5 #6 #7
    // sync.mutex cv id=0: the producer side; its 2 tokens are drained before the return  // #20
    const int32_t group = GetCubeIdx();  // #21
    const int32_t start = (group * 256) / 20;  // #22 #23
    const int32_t stop = ((group + 1) * 256) / 20;  // #24 #25 #26
    for (int32_t tile = start; tile < stop; tile += 1) {  // #167
        ev_fix_m_valid_1.wait();  // #228
        for (int32_t stage = 0; stage < 11; stage += 1) {  // #161
            const int32_t k = stage * 480;  // #57
            const int32_t slot = (tile * 11) + stage;  // #58 #59
            const Tensor<bfloat16_t, Position::L1> lhs = left.get(slot);  // #60
            const Tensor<bfloat16_t, Position::L1> rhs = right.get(slot);  // #61
            const GMTensor<bfloat16_t> view_1 = x[k];  // #64
            ev_mte1_mte2_valid_1.wait();  // #244
            gm_to_l1_nd2nz(lhs, view_1, 16, 480, 16, 5280);  // #65
            const int32_t row_1 = (stage * 256) + tile;  // #66 #67
            const GMTensor<bfloat16_t> view_2 = weight[(row_1 * 122880)];  // #70
            gm_to_l1(rhs, GMTensor<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uint64_t>(view_2.ptr()) + (1ULL << 44))), 1, 7680, 0, 0);  // #71
            ev_mte2_mte1_ready_1.set();  // #245
            ev_mte2_mte1_ready_1.wait();  // #246
            if (stage != 0) {  // #72 #169
                for (int32_t _subk = 0; _subk < 480; _subk += 48) {  // #196
                    const int32_t min_1 = Min(480 - _subk, 48);  // #176 #177
                    const int32_t idiv_1 = min_1 + 15;  // #367
                    const int32_t ceil_div_1 = idiv_1 / 16;  // #178
                    const int32_t mul_19 = ceil_div_1 * 16;  // #179
                    const int32_t idiv_2 = min_1 + 15;  // #368
                    const int32_t ceil_div_2 = idiv_2 / 16;  // #180
                    const int32_t mul_20 = ceil_div_2 * 16;  // #181
                    const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.get(_l0acnt);  // #182
                    const Tensor<bfloat16_t, Position::L0A> l0a_view = _l0a.get(_l0acnt).as<bfloat16_t>();  // #183
                    const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.get(_l0bcnt);  // #184
                    const Tensor<bfloat16_t, Position::L0B> l0b_view = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #185
                    const Tensor<bfloat16_t, Position::L1> lhs_tile = left.get(slot)[(((_subk / 16) * 256) + (_subk % 16))];  // #186
                    ev_m_mte1_valid_1.wait();  // #234
                    l1_to_l0<false>(l0a_view, lhs_tile, 16, 480, 16, mul_19);  // #187
                    const Tensor<bfloat16_t, Position::L1> rhs_tile = right.get(slot)[(((_subk / 16) * 4096) + (_subk % 16))];  // #188
                    l1_to_l0<false>(l0b_view, rhs_tile, 256, 480, 256, mul_20);  // #189
                    ev_mte1_m_ready_1.set();  // #235
                    ev_mte1_m_ready_1.wait();  // #236
                    mmad(product, l0a_view, l0b_view, 16, 256, min_1, false);  // #190
                    PipeBarrier<PIPE_M>();  // #191
                    _l0acnt = _l0acnt + 1;  // #192 #193
                    _l0bcnt = _l0bcnt + 1;  // #194 #195
                    ev_m_mte1_valid_1.set();  // #240
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 480; _subk_1 += 48) {  // #220
                    const int32_t min_2 = Min(480 - _subk_1, 48);  // #197 #198
                    const int32_t idiv_3 = min_2 + 15;  // #369
                    const int32_t ceil_div_3 = idiv_3 / 16;  // #199
                    const int32_t mul_21 = ceil_div_3 * 16;  // #200
                    const int32_t idiv_4 = min_2 + 15;  // #370
                    const int32_t ceil_div_4 = idiv_4 / 16;  // #201
                    const int32_t mul_22 = ceil_div_4 * 16;  // #202
                    const Tensor<uint8_t, Position::L0A> l0a_slot_1 = _l0a.get(_l0acnt);  // #203
                    const Tensor<bfloat16_t, Position::L0A> l0a_view_1 = _l0a.get(_l0acnt).as<bfloat16_t>();  // #204
                    const Tensor<uint8_t, Position::L0B> l0b_slot_1 = _l0b.get(_l0bcnt);  // #205
                    const Tensor<bfloat16_t, Position::L0B> l0b_view_1 = _l0b.get(_l0bcnt).as<bfloat16_t>();  // #206
                    const Tensor<bfloat16_t, Position::L1> lhs_tile_1 = left.get(slot)[(((_subk_1 / 16) * 256) + (_subk_1 % 16))];  // #207
                    ev_m_mte1_valid_1.wait();  // #237
                    l1_to_l0<false>(l0a_view_1, lhs_tile_1, 16, 480, 16, mul_21);  // #208
                    const Tensor<bfloat16_t, Position::L1> rhs_tile_1 = right.get(slot)[(((_subk_1 / 16) * 4096) + (_subk_1 % 16))];  // #209
                    l1_to_l0<false>(l0b_view_1, rhs_tile_1, 256, 480, 256, mul_22);  // #210
                    const bool _subk_1_is0 = _subk_1 == 0;  // #211
                    ev_mte1_m_ready_1.set();  // #238
                    ev_mte1_m_ready_1.wait();  // #239
                    if (_subk_1_is0) {  // #214
                        mmad(product, l0a_view_1, l0b_view_1, 16, 256, min_2, true);  // #212
                    } else {
                        mmad(product, l0a_view_1, l0b_view_1, 16, 256, min_2, false);  // #213
                    }
                    PipeBarrier<PIPE_M>();  // #215
                    _l0acnt = _l0acnt + 1;  // #216 #217
                    _l0bcnt = _l0bcnt + 1;  // #218 #219
                    ev_m_mte1_valid_1.set();  // #241
                }
            }
            ev_mte1_mte2_valid_1.set();  // #247
        }
        WAIT_VEC<PIPE_S>(0);  // #76
        const int32_t bridge_slot1 = tile & 1;  // #221
        const int32_t cube_idx2 = GetCubeIdx();  // #222
        const GMTensor<bfloat16_t> slot_1 = bridge[((cube_idx2 * 8192) + (bridge_slot1 * 4096))];  // #223
        ev_m_fix_ready_1.set();  // #229
        ev_m_fix_ready_1.wait();  // #230
        l0c_to_gm_nz2nd(slot_1, product, 16, 256, 256, 16, false, 0.0f, 0, false, false);  // #78
        CUBE_READY<PIPE_FIX>(0);  // #79
        ev_fix_m_valid_1.set();  // #231
    }
    WAIT_VEC<PIPE_S>(0);  // #158
    WAIT_VEC<PIPE_S>(0);  // #158
    return;  // #158
}


__aicore__ inline void huginn_vocab_argmax_vec(GM_ADDR x_, GM_ADDR weight_, GM_ADDR lane_ids_, GM_ADDR out_, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> x((__gm__ bfloat16_t*)x_);
    GMTensor<bfloat16_t> weight((__gm__ bfloat16_t*)weight_);
    GMTensor<float> lane_ids((__gm__ float*)lane_ids_);
    GMTensor<float> out((__gm__ float*)out_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d0_1;  // guards ids, incoming #248
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_d0_1;  // guards ids, incoming #249
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d1_1;  // guards ids, incoming #250
    SEvent<PIPE_V, PIPE_MTE2, 1, 1> ev_v_mte2_valid_d1_1;  // guards ids, incoming #251
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_v_s_ready_d0_1;  // guards reduced #260
    SEvent<PIPE_V, PIPE_S, 0, 1> ev_v_s_ready_d1_1;  // guards reduced #261
    SEvent<PIPE_V, PIPE_S, 0, 2> ev_v_s_ready_d2_1;  // guards reduced #262
    int32_t _l0acnt = 0;  // #277
    int32_t _l0bcnt = 0;  // #278
    const GMTensor<bfloat16_t> bridge((__gm__ bfloat16_t*)(workspace + (0)));  // #288 #283 #284 #285 #286
    const Tensor<bfloat16_t, Position::UB> incoming((uint64_t)(0));  // #289
    const Tensor<float, Position::UB> ids((uint64_t)(4096));  // #290
    const Tensor<float, Position::UB> score((uint64_t)(5120));  // #291
    const Tensor<float, Position::UB> selected((uint64_t)(6144));  // #292
    const Tensor<uint8_t, Position::UB> mask((uint64_t)(7168));  // #293
    const Tensor<int16_t, Position::UB> abs_mask((uint64_t)(7200));  // #294
    const Tensor<int16_t, Position::UB> magnitude((uint64_t)(7712));  // #295
    const Tensor<float, Position::UB> sentinel((uint64_t)(8224));  // #296
    const Tensor<float, Position::UB> partial((uint64_t)(8256));  // #297
    const Tensor<float, Position::UB> reduced((uint64_t)(8512));  // #298
    const Tensor<float, Position::UB> best((uint64_t)(8544));  // #299
    VEC_READY<PIPE_MTE2>(0);  // #300
    VEC_READY<PIPE_MTE2>(0);  // #300
    const int32_t group = GetCubeIdx();  // #301
    const int32_t start = (group * 256) / 20;  // #302 #303
    const int32_t stop = ((group + 1) * 256) / 20;  // #304 #305 #306
    const int32_t subblock_id = GetSubBlockIdx();  // #27
    const int32_t row_offset = subblock_id * 8;  // #28
    ev_v_mte2_valid_d0_1.wait();  // #252
    gm_to_ub_pad(ids, lane_ids, 1, 1024, 0, 0);  // #29
    vector_dup(sentinel.ptr(), (float)(256.0f), (uint8_t)(1), (uint16_t)0, 1, (uint8_t)0, 0);  // #30
    const Tensor<int32_t, Position::UB> view = abs_mask.as<int32_t>();  // #307
    SetMaskCount();  // #32
    SetVectorMask(128);  // #32
    vector_dup(view.ptr(), (int32_t)(2147450879), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #32
    SetMaskNorm();  // #32
    ResetMask();  // #32
    for (int32_t row = 0; row < 8; row += 1) {  // #160
        const int32_t mul_5 = row * 8;  // #35
        best.store(mul_5, (float)(65536.0f));  // #36 #37
        best.store(mul_5 + 1, (float)(65536.0f));  // #40 #41 #42
        best.store(mul_5 + 2, (float)(65536.0f));  // #45 #46 #47
        for (int32_t column = 3; column < 8; column += 1) {  // #159
            best.store((row * 8) + column, (float)(0.0f));  // #49 #50 #51 #52
        }
    }
    for (int32_t tile = start; tile < stop; tile += 1) {  // #365
        for (int32_t stage = 0; stage < 11; stage += 1) {  // #359
            if (stage != 0) {  // #321 #358
                for (int32_t _subk = 0; _subk < 480; _subk += 48) {  // #338
                    _l0acnt = _l0acnt + 1;  // #334 #335
                    _l0bcnt = _l0bcnt + 1;  // #336 #337
                }
            } else {
                for (int32_t _subk_1 = 0; _subk_1 < 480; _subk_1 += 48) {  // #357
                    _l0acnt = _l0acnt + 1;  // #353 #354
                    _l0bcnt = _l0bcnt + 1;  // #355 #356
                }
            }
        }
        WAIT_CUBE<PIPE_S>(0);  // #80
        const int32_t bridge_slot3 = tile & 1;  // #363
        const int32_t cube_idx4 = GetCubeIdx();  // #364
        const GMTensor<bfloat16_t> view_3 = bridge[(((cube_idx4 * 8192) + (bridge_slot3 * 4096)) + (row_offset * 256))];  // #84
        ev_v_mte2_valid_d1_1.wait();  // #254
        gm_to_ub_pad(incoming, view_3, 8, 512, 0, 0);  // #85
        VEC_READY<PIPE_MTE2>(0);  // #86
        ev_mte2_v_ready_d1_1.set();  // #255
        ev_mte2_v_ready_d1_1.wait();  // #256
        for (int32_t row_2 = 0; row_2 < 8; row_2 += 1) {  // #166
            const Tensor<bfloat16_t, Position::UB> logits = incoming[(row_2 * 256)];  // #90
            const Tensor<int16_t, Position::UB> view_4 = incoming.as<int16_t>()[(row_2 * 256)];  // #91
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #92
            SetMaskCount();  // #92
            SetVectorMask(256);  // #92
            // A signless BF16 NaN bit pattern is greater than 0x7f80 (infinity).
            vand(magnitude.ptr(), view_4.ptr(), abs_mask.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #92
            SetMaskNorm();  // #92
            ResetMask();  // #92
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #93
            SetMaskCount();  // #93
            SetVectorMask(256);  // #93
            vconv_s162f32(selected.ptr(), magnitude.ptr(), (uint8_t)(4), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #93
            SetMaskNorm();  // #93
            ResetMask();  // #93
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #94
            vcmpvs_gt((__ubuf__ uint8_t*)(mask.ptr()), selected.ptr(), (float)(32640.0f), (uint8_t)(4), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)8);  // #94
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #95
            set_cmpmask(sentinel.ptr());  // #95
            pipe_barrier(PIPE_V);  // #95
            vsel(selected.ptr(), ids.ptr(), (__ubuf__ float*)(mask.ptr()), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)0, (uint8_t)1);  // #95
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #96
            SetVectorMaskByCount(64);  // #96
            vcmin(partial.ptr(), selected.ptr(), (uint8_t)(4), 1, 1, 8, Order_t::ONLY_VALUE);  // #96
            ResetMask();  // #96
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #97
            SetVectorMaskByCount(4);  // #97
            vcmin(reduced.ptr(), partial.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #97
            ResetMask();  // #97
            ev_v_s_ready_d0_1.set();  // #263
            ev_v_s_ready_d0_1.wait();  // #264
            const float nan_lane = reduced.load(0);  // #99
            if (nan_lane < 256.0f) {  // #100 #144
                const float nan_id = (float)(tile * 256) + nan_lane;  // #101 #102 #103
                if (nan_id < best.load((row_2 * 8) + 2)) {  // #105 #106 #107 #108 #113
                    best.store((row_2 * 8) + 2, (float)(nan_id));  // #110 #111 #112
                }
            } else {
                SetMaskCount();  // #114
                SetVectorMask(256);  // #114
                vconv_bf162f32(score.ptr(), logits.ptr(), (uint8_t)(4), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #114
                SetMaskNorm();  // #114
                ResetMask();  // #114
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #115
                SetVectorMaskByCount(64);  // #115
                vcmax(partial.ptr(), score.ptr(), (uint8_t)(4), 1, 1, 8, Order_t::ONLY_VALUE);  // #115
                ResetMask();  // #115
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #116
                SetVectorMaskByCount(4);  // #116
                vcmax(reduced.ptr(), partial.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #116
                ResetMask();  // #116
                ev_v_s_ready_d1_1.set();  // #265
                ev_v_s_ready_d1_1.wait();  // #266
                const float highest = reduced.load(0);  // #118
                const bool cmp_3 = tile == start;  // #119
                bool choice_state = false;  // #162
                if (cmp_3) {  // #126
                    choice_state = true;  // #163
                } else {
                    choice_state = highest > best.load(row_2 * 8);  // #121 #122 #123 #164
                }
                const bool choice = (bool)(choice_state);  // #165
                if (choice) {  // #143
                    vcmpvs_eq((__ubuf__ uint8_t*)(mask.ptr()), score.ptr(), (float)(highest), (uint8_t)(4), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)8);  // #127
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #128
                    set_cmpmask(sentinel.ptr());  // #128
                    pipe_barrier(PIPE_V);  // #128
                    vsel(selected.ptr(), ids.ptr(), (__ubuf__ float*)(mask.ptr()), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)8, (uint8_t)8, (uint8_t)0, (uint8_t)1);  // #128
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #129
                    SetVectorMaskByCount(64);  // #129
                    vcmin(partial.ptr(), selected.ptr(), (uint8_t)(4), 1, 1, 8, Order_t::ONLY_VALUE);  // #129
                    ResetMask();  // #129
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #130
                    SetVectorMaskByCount(4);  // #130
                    vcmin(reduced.ptr(), partial.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #130
                    ResetMask();  // #130
                    ev_v_s_ready_d2_1.set();  // #267
                    ev_v_s_ready_d2_1.wait();  // #268
                    const float lane = reduced.load(0);  // #132
                    best.store(row_2 * 8, (float)(highest));  // #134 #135
                    best.store((row_2 * 8) + 1, (float)((float)(tile * 256) + lane));  // #140 #141 #136 #137 #138 #142
                }
                ev_v_s_ready_d1_1.set();  // #269
                ev_v_s_ready_d1_1.wait();  // #270
            }
            ev_v_s_ready_d0_1.set();  // #271
            ev_v_s_ready_d0_1.wait();  // #272
        }
        ev_v_mte2_valid_d1_1.set();  // #257
    }
    ev_mte2_v_ready_d0_1.set();  // #258
    ev_mte2_v_ready_d0_1.wait();  // #259
    PipeBarrier<PIPE_ALL>();  // #150
    const int32_t dest = (group * 16) + row_offset;  // #151 #152
    const GMTensor<float> view_5 = out[(dest * 8)];  // #155
    ub_to_gm_pad(view_5, best, 8, 32, 0, 0);  // #156
    ev_v_mte2_valid_d0_1.set();  // #253
    return;  // #366
}

extern "C" __global__ __aicore__ void huginn_loopmax_vocab_direct(
    GM_ADDR x, GM_ADDR weight, GM_ADDR lanes, GM_ADDR out, GM_ADDR workspace)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        huginn_vocab_argmax_cube(x, weight, lanes, out, workspace);
    }
    if ASCEND_IS_AIV {
        huginn_vocab_argmax_vec(x, weight, lanes, out, workspace);
    }
}
