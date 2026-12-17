/*
 * Copyright (c) 2026 The vLLM Ascend Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
#include "types.h"
#include "ds_sample_kernel.h"

using namespace AscendC;

namespace ds_topk {
namespace sample {
static constexpr uint32_t NUM_AIV = 40;
static constexpr float NEG_INF_F = -3.402823466e+38f;
static constexpr uint32_t INVALID_TOKEN_ID = 0xFFFFFFFFu;

__aicore__ inline float neg_inf_exact() {
    uint32_t u = 0xFF800000u;  // IEEE-754 -infinity
    return *reinterpret_cast<float*>(&u);
}
__aicore__ inline uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

__aicore__ inline uint32_t fp32_to_ord(float x) {
    uint32_t u = *reinterpret_cast<uint32_t*>(&x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__aicore__ inline float ord_to_fp32(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
    return *reinterpret_cast<float*>(&u);
}

__aicore__ inline uint32_t choose_coprime_stride(uint32_t n) {
    if (n <= 1) return 1;
    uint32_t s = 7;
    if (s >= n) s = 1;
    while (s > 1) {
        uint32_t a = s, b = n;
        while (b != 0) { uint32_t t = a % b; a = b; b = t; }
        if (a == 1) return s;
        s += 2;
        if (s >= n) return 1;
    }
    return 1;
}

__aicore__ inline void sync_s_to_v() {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void sync_v_to_s() {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void load_gm_to_ub(LocalTensor<T>& dst, GlobalTensor<T>& src, uint64_t offset, uint32_t count) {
    constexpr uint64_t ELEMS_PER_BLK = 32ULL / sizeof(T);
    if ((offset % ELEMS_PER_BLK == 0ULL) && (count % static_cast<uint32_t>(ELEMS_PER_BLK) == 0u)) {
        DataCopy(dst, src[offset], count);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, src[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void store_ub_to_gm(GlobalTensor<T>& dst, LocalTensor<T>& src, uint64_t offset, uint32_t count) {
    constexpr uint64_t ELEMS_PER_BLK = 32ULL / sizeof(T);
    if ((offset % ELEMS_PER_BLK == 0ULL) && (count % static_cast<uint32_t>(ELEMS_PER_BLK) == 0u)) {
        DataCopy(dst[offset], src, count);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], src, copyParams);
    }
}

__aicore__ inline void StoreRowOutput(
    uint32_t row_id,
    TBuf<QuePosition::VECCALC>& scalarBuf,
    GlobalTensor<int32_t>& outTokGm,
    GlobalTensor<float>& outProbGm,
    bool out_int64,
    int32_t tok,
    float prob) {
    LocalTensor<float> scF = scalarBuf.Get<float>();
    LocalTensor<int32_t> scI = scalarBuf.Get<int32_t>();
    scI.SetValue(0, tok);
    if (out_int64) {
        scI.SetValue(1, tok < 0 ? -1 : 0);
    }
    scF.SetValue(8, prob);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyExtParams cp4{1, 4, 0, 0, 0};
    if (out_int64) {
        DataCopyExtParams cp8{1, 8, 0, 0, 0};
        DataCopyPad(outTokGm[static_cast<uint64_t>(row_id) * 2ULL], scI, cp8);
    } else {
        DataCopyPad(outTokGm[static_cast<uint64_t>(row_id)], scI, cp4);
    }
    DataCopyPad(outProbGm[static_cast<uint64_t>(row_id)], scF[8], cp4);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// Shared UB-native hardware GatherMask compactor (k <= 512, proof-safe +32 headroom).
// Uses vectorized GatherMask for GT/EQ filtering plus hybrid tie-breaking:
// O(1) vectorized ReduceMin for need==1, vectorized token-id binary search
// (CompareScalar + GatherMask, O(N_eq log V) vectorized) when n_eq > 32, and
// bounded scalar max-heap for tiny tie sets (n_eq <= 32) or vocab > 2^24.
__aicore__ inline void CompactLinearFp32(
    LocalTensor<float>& candVal,
    LocalTensor<uint32_t>& candIdx,
    LocalTensor<float>& tmpVal,
    LocalTensor<uint32_t>& tmpIdx,
    LocalTensor<uint8_t>& maskU8,
    uint32_t& candCnt,
    uint32_t k,
    float& threshold,
    uint32_t& threshold_idx,
    bool has_prev_thr
) {
    if (candCnt <= k) {
        if (candCnt == k) {
            ReduceMin<float>(tmpVal, candVal, tmpIdx.ReinterpretCast<float>(), candCnt, false);
            sync_v_to_s();
            threshold = tmpVal.GetValue(0);
            uint32_t max_eq_id = 0u;
            for (uint32_t i = 0; i < candCnt; ++i) {
                if (candVal.GetValue(i) == threshold) {
                    uint32_t id = candIdx.GetValue(i);
                    if (id != INVALID_TOKEN_ID && id > max_eq_id) {
                        max_eq_id = id;
                    }
                }
            }
            threshold_idx = max_eq_id;
        }
        return;
    }

    LocalTensor<uint32_t> maskU32 = maskU8.ReinterpretCast<uint32_t>();
    GatherMaskParams gmParams{1, 1, 8, 8};

    float pad_val = neg_inf_exact();
    uint32_t cmp_len = align_up_u32(candCnt, 64);
    if (candCnt < cmp_len) {
        sync_v_to_s();
        for (uint32_t i = candCnt; i < cmp_len; ++i) {
            candVal.SetValue(i, pad_val);
            candIdx.SetValue(i, INVALID_TOKEN_ID);
        }
        sync_s_to_v();
    }

    ReduceMax<float>(tmpVal, candVal, tmpIdx.ReinterpretCast<float>(), candCnt, false);
    sync_v_to_s();
    uint32_t hi_ord = fp32_to_ord(tmpVal.GetValue(0));

    uint32_t lo_ord;
    if (has_prev_thr) {
        lo_ord = fp32_to_ord(threshold);
        if (lo_ord > hi_ord) lo_ord = hi_ord;
    } else {
        ReduceMin<float>(tmpVal, candVal, tmpIdx.ReinterpretCast<float>(), candCnt, false);
        sync_v_to_s();
        lo_ord = fp32_to_ord(tmpVal.GetValue(0));
    }

    while (lo_ord < hi_ord) {
        uint32_t mid_ord = lo_ord + ((hi_ord - lo_ord + 1u) >> 1);
        float mid_v = ord_to_fp32(mid_ord);
        CompareScalar(maskU8, candVal, mid_v, CMPMODE::GE, cmp_len);
        PipeBarrier<PIPE_V>();
        uint64_t rsvdGe = 0;
        GatherMask(tmpVal, candVal, maskU32, true, cmp_len, gmParams, rsvdGe);
        PipeBarrier<PIPE_V>();
        uint32_t cnt_ge = static_cast<uint32_t>(rsvdGe);
        if (cnt_ge == k) {
            uint64_t rsvdIdx = 0;
            GatherMask(tmpIdx, candIdx, maskU32, true, cmp_len, gmParams, rsvdIdx);
            PipeBarrier<PIPE_V>();
            ReduceMin<float>(candVal, tmpVal, candIdx.ReinterpretCast<float>(), k, false);
            sync_v_to_s();
            threshold = candVal.GetValue(0);
            uint32_t max_eq_id = 0u;
            for (uint32_t i = 0; i < k; ++i) {
                if (tmpVal.GetValue(i) == threshold) {
                    uint32_t id = tmpIdx.GetValue(i);
                    if (id != INVALID_TOKEN_ID && id > max_eq_id) {
                        max_eq_id = id;
                    }
                }
            }
            threshold_idx = max_eq_id;
            sync_s_to_v();
            uint32_t copy_k = align_up_u32(k, 8);
            DataCopy(candVal, tmpVal, copy_k);
            DataCopy(candIdx, tmpIdx, copy_k);
            PipeBarrier<PIPE_V>();
            candCnt = k;
            return;
        }
        if (cnt_ge > k) lo_ord = mid_ord;
        else hi_ord = mid_ord - 1u;
    }

    float exact_thr = ord_to_fp32(lo_ord);
    threshold = exact_thr;

    CompareScalar(maskU8, candVal, exact_thr, CMPMODE::GT, cmp_len);
    PipeBarrier<PIPE_V>();
    uint64_t rsvdGt = 0, rsvdGtIdx = 0;
    GatherMask(tmpVal, candVal, maskU32, true, cmp_len, gmParams, rsvdGt);
    PipeBarrier<PIPE_V>();
    if (rsvdGt > 0) {
        GatherMask(tmpIdx, candIdx, maskU32, true, cmp_len, gmParams, rsvdGtIdx);
        PipeBarrier<PIPE_V>();
    }
    uint32_t n_gt = static_cast<uint32_t>(rsvdGt);
    if (n_gt > k) n_gt = k;

    if (n_gt < k) {
        uint32_t need = k - n_gt;
        CompareScalar(maskU8, candVal, exact_thr, CMPMODE::EQ, cmp_len);
        PipeBarrier<PIPE_V>();
        uint32_t eq_off = align_up_u32(n_gt, 8);
        uint64_t rsvdEqIdx = 0;
        GatherMask(tmpIdx[eq_off], candIdx, maskU32, true, cmp_len, gmParams, rsvdEqIdx);
        PipeBarrier<PIPE_V>();
        uint32_t n_eq = static_cast<uint32_t>(rsvdEqIdx);

        bool vec_tie_done = false;
        constexpr uint32_t VEC_TIE_HYBRID_MIN_NEQ = 32u;
        if (n_eq > VEC_TIE_HYBRID_MIN_NEQ && exact_thr != neg_inf_exact()) {
            uint32_t eq_al8 = align_up_u32(n_eq, 8);
            uint32_t eq_cmp_len = align_up_u32(n_eq, 64);
            Cast(candVal, tmpIdx[eq_off].ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, eq_al8);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> redBuf = candIdx.ReinterpretCast<float>();
            ReduceMin<float>(redBuf, candVal, redBuf[64], n_eq, false);
            PipeBarrier<PIPE_V>();
            ReduceMax<float>(redBuf[8], candVal, redBuf[64], n_eq, false);
            sync_v_to_s();
            float min_id_f = redBuf.GetValue(0);
            float max_id_f = redBuf.GetValue(8);
            if (min_id_f >= 0.0f && max_id_f <= 16777215.0f) {
                if (need == 1u) {
                    uint32_t min_id = static_cast<uint32_t>(static_cast<int32_t>(min_id_f));
                    threshold_idx = min_id;
                    tmpVal.SetValue(n_gt, exact_thr);
                    tmpIdx.SetValue(n_gt, min_id);
                    sync_s_to_v();
                    vec_tie_done = true;
                } else if (n_eq <= need) {
                    if ((n_gt & 7u) == 0u) {
                        sync_s_to_v();
                        Duplicate(tmpVal[n_gt], exact_thr, eq_al8);
                        if (eq_off != n_gt) {
                            DataCopy(tmpIdx[n_gt], tmpIdx[eq_off], eq_al8);
                        }
                        PipeBarrier<PIPE_V>();
                    } else {
                        for (uint32_t i = 0; i < n_eq; ++i) {
                            tmpVal.SetValue(n_gt + i, exact_thr);
                            tmpIdx.SetValue(n_gt + i, tmpIdx.GetValue(eq_off + i));
                        }
                        sync_s_to_v();
                    }
                    vec_tie_done = true;
                } else {
                    if (n_eq < eq_cmp_len) {
                        constexpr float POS_INF_F = 3.402823466e+38f;
                        for (uint32_t i = n_eq; i < eq_cmp_len; ++i) {
                            candVal.SetValue(i, POS_INF_F);
                        }
                    }
                    sync_s_to_v();

                    uint32_t lo = static_cast<uint32_t>(static_cast<int32_t>(min_id_f));
                    uint32_t hi = static_cast<uint32_t>(static_cast<int32_t>(max_id_f));
                    uint32_t picked_cnt = 0;
                    while (lo <= hi) {
                        uint32_t mid = lo + ((hi - lo) >> 1);
                        CompareScalar(maskU8, candVal, static_cast<float>(static_cast<int32_t>(mid)), CMPMODE::LE, eq_cmp_len);
                        PipeBarrier<PIPE_V>();
                        uint64_t rsvdLe = 0;
                        GatherMask(redBuf, candVal, maskU32, true, eq_cmp_len, gmParams, rsvdLe);
                        PipeBarrier<PIPE_V>();
                        uint32_t cnt_le = static_cast<uint32_t>(rsvdLe);
                        if (cnt_le == need) {
                            picked_cnt = cnt_le;
                            break;
                        }
                        if (cnt_le < need) {
                            lo = mid + 1u;
                        } else {
                            if (mid == 0u) break;
                            hi = mid - 1u;
                        }
                    }

                    if (picked_cnt == need) {
                        ReduceMax<float>(candVal, redBuf, candVal[64], need, false);
                        sync_v_to_s();
                        threshold_idx = static_cast<uint32_t>(static_cast<int32_t>(candVal.GetValue(0)));
                        sync_s_to_v();

                        uint32_t need_al8 = align_up_u32(need, 8);
                        Cast(candVal.ReinterpretCast<int32_t>(), redBuf, RoundMode::CAST_RINT, need_al8);
                        PipeBarrier<PIPE_V>();
                        if ((n_gt & 7u) == 0u) {
                            Duplicate(tmpVal[n_gt], exact_thr, need_al8);
                            DataCopy(tmpIdx[n_gt], candVal.ReinterpretCast<uint32_t>(), need_al8);
                            PipeBarrier<PIPE_V>();
                        } else {
                            sync_v_to_s();
                            LocalTensor<uint32_t> pickedU32 = candVal.ReinterpretCast<uint32_t>();
                            for (uint32_t i = 0; i < need; ++i) {
                                tmpVal.SetValue(n_gt + i, exact_thr);
                                tmpIdx.SetValue(n_gt + i, pickedU32.GetValue(i));
                            }
                            sync_s_to_v();
                        }
                        vec_tie_done = true;
                    }
                }
            }
        }

        if (!vec_tie_done) {
            sync_v_to_s();
            // Exact scalar bounded max-heap fallback (used only when vocab > 2^24 or exact_thr == -inf).
            uint32_t heap_sz = 0;
            for (uint32_t i = 0; i < n_eq; ++i) {
                uint32_t id = tmpIdx.GetValue(eq_off + i);
                if (id == INVALID_TOKEN_ID) {
                    continue;
                }
                if (heap_sz < need) {
                    uint32_t pos = heap_sz++;
                    candIdx.SetValue(pos, id);
                    while (pos > 0) {
                        uint32_t parent = (pos - 1u) >> 1;
                        uint32_t p_val = candIdx.GetValue(parent);
                        if (p_val >= id) break;
                        candIdx.SetValue(pos, p_val);
                        candIdx.SetValue(parent, id);
                        pos = parent;
                    }
                } else if (id < candIdx.GetValue(0)) {
                    candIdx.SetValue(0, id);
                    uint32_t pos = 0;
                    while (true) {
                        uint32_t left = (pos << 1) + 1u;
                        if (left >= need) break;
                        uint32_t right = left + 1u;
                        uint32_t largest = left;
                        uint32_t best_val = candIdx.GetValue(left);
                        if (right < need) {
                            uint32_t r_val = candIdx.GetValue(right);
                            if (r_val > best_val) {
                                largest = right;
                                best_val = r_val;
                            }
                        }
                        if (id >= best_val) break;
                        candIdx.SetValue(pos, best_val);
                        candIdx.SetValue(largest, id);
                        pos = largest;
                    }
                }
            }
            threshold_idx = (heap_sz > 0) ? candIdx.GetValue(0) : INVALID_TOKEN_ID;
            for (uint32_t i = 0; i < heap_sz; ++i) {
                tmpVal.SetValue(n_gt + i, exact_thr);
                tmpIdx.SetValue(n_gt + i, candIdx.GetValue(i));
            }
            sync_s_to_v();
        }
    } else {
        threshold_idx = INVALID_TOKEN_ID;
    }
    uint32_t copy_k = align_up_u32(k, 8);
    DataCopy(candVal, tmpVal, copy_k);
    DataCopy(candIdx, tmpIdx, copy_k);
    PipeBarrier<PIPE_V>();
    candCnt = k;
}

// ============================================================================
// In-UB Fused Sort + Temperature + Safe Softmax + Top-P + Inverse-CDF Sampling
// Zero intermediate HBM writes! (k <= 512)
// ============================================================================
__aicore__ inline void SampleFromTopKInUB(
    LocalTensor<float>& candVal,
    LocalTensor<uint32_t>& candIdx,
    LocalTensor<float>& tmpVal,
    LocalTensor<uint32_t>& tmpIdx,
    LocalTensor<float>& workBuf,
    uint32_t k,
    float temp,
    float p_thresh,
    float u_rand,
    int32_t& out_tok,
    float& out_prob
) {
    if (k == 1) {
        sync_v_to_s();
        out_tok = static_cast<int32_t>(candIdx.GetValue(0));
        out_prob = 1.0f;
        return;
    }

    if (temp <= 0.0f) {
        // Canonical greedy argmax: highest logit, smallest token_id on ties
        sync_v_to_s();
        float best_val = candVal.GetValue(0);
        uint32_t best_id = candIdx.GetValue(0);
        for (uint32_t i = 1; i < k; ++i) {
            float v = candVal.GetValue(i);
            uint32_t id = candIdx.GetValue(i);
            if (v > best_val || (v == best_val && id < best_id)) {
                best_val = v;
                best_id = id;
            }
        }
        out_tok = static_cast<int32_t>(best_id);
        out_prob = 1.0f;
        return;
    }

    // 1. Sort top-k descending in UB (k <= 512 -> pad_k <= 512 -> 4 KB sort buffer)
    uint32_t pad_k = align_up_u32(k, 32);
    if (k < pad_k) {
        for (uint32_t i = k; i < pad_k; ++i) {
            candVal.SetValue(i, neg_inf_exact());
            candIdx.SetValue(i, INVALID_TOKEN_ID);
        }
        sync_s_to_v();
    }
    uint32_t rep = pad_k / 32u;
    LocalTensor<float> concatBuf = tmpVal;                   // [0 .. 2*pad_k - 1]
    LocalTensor<float> sortDst = tmpIdx.ReinterpretCast<float>();  // [0 .. 2*pad_k - 1]
    LocalTensor<float> sortTmp = workBuf;                    // [0 .. 2*pad_k - 1]
    Concat(concatBuf, candVal, sortTmp, rep);
    PipeBarrier<PIPE_V>();
    Sort<float, true>(sortDst, concatBuf, candIdx, sortTmp, rep);
    PipeBarrier<PIPE_V>();
    Extract(candVal, candIdx, sortDst, rep);
    PipeBarrier<PIPE_V>();

    // 2. Vectorized Safe Softmax with Temperature in UB:
    // Canonicalize equal-value ties by ascending token_id for strict batch/split determinism.
    // Uses hardware AscendC::Sort on negated float(token_id) for runs > 16 (O(len log len) vectorized)
    // and insertion sort for tiny runs (<= 16), with scalar heapsort fallback when vocab > 2^24.
    {
        uint32_t i = 0;
        while (i < k) {
            float v = candVal.GetValue(i);
            uint32_t j = i + 1;
            while (j < k && candVal.GetValue(j) == v) {
                ++j;
            }
            uint32_t run_len = j - i;
            if (run_len > 1) {
                if (run_len <= 16) {
                    for (uint32_t a = i + 1; a < j; ++a) {
                        uint32_t key = candIdx.GetValue(a);
                        uint32_t b = a;
                        while (b > i && candIdx.GetValue(b - 1) > key) {
                            candIdx.SetValue(b, candIdx.GetValue(b - 1));
                            --b;
                        }
                        candIdx.SetValue(b, key);
                    }
                } else {
                    uint32_t len_al8 = align_up_u32(run_len, 8);
                    if ((i & 7u) == 0u) {
                        sync_s_to_v();
                        DataCopy(tmpIdx, candIdx[i], len_al8);
                        PipeBarrier<PIPE_V>();
                    } else {
                        for (uint32_t p = 0; p < run_len; ++p) {
                            tmpIdx.SetValue(p, candIdx.GetValue(i + p));
                        }
                        sync_s_to_v();
                    }
                    Cast(tmpVal, tmpIdx.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, len_al8);
                    PipeBarrier<PIPE_V>();
                    ReduceMin<float>(workBuf, tmpVal, workBuf[64], run_len, false);
                    PipeBarrier<PIPE_V>();
                    ReduceMax<float>(workBuf[8], tmpVal, workBuf[64], run_len, false);
                    sync_v_to_s();
                    float rmin = workBuf.GetValue(0);
                    float rmax = workBuf.GetValue(8);
                    if (rmin >= 0.0f && rmax <= 16777215.0f) {
                        uint32_t pad_len = align_up_u32(run_len, 32);
                        sync_s_to_v();
                        Muls(tmpVal, tmpVal, -1.0f, len_al8);
                        PipeBarrier<PIPE_V>();
                        if (run_len < pad_len) {
                            sync_v_to_s();
                            for (uint32_t p = run_len; p < pad_len; ++p) {
                                tmpVal.SetValue(p, neg_inf_exact());
                                tmpIdx.SetValue(p, INVALID_TOKEN_ID);
                            }
                            sync_s_to_v();
                        }
                        uint32_t sub_rep = pad_len / 32u;
                        LocalTensor<float> subConcat = tmpVal[1024];
                        LocalTensor<float> subSortDst = tmpIdx.ReinterpretCast<float>()[1024];
                        Concat(subConcat, tmpVal, workBuf, sub_rep);
                        PipeBarrier<PIPE_V>();
                        Sort<float, true>(subSortDst, subConcat, tmpIdx, workBuf, sub_rep);
                        PipeBarrier<PIPE_V>();
                        Extract(tmpVal, tmpIdx, subSortDst, sub_rep);
                        PipeBarrier<PIPE_V>();
                        if (i == 0 && run_len == k) {
                            DataCopy(candIdx, tmpIdx, align_up_u32(k, 8));
                            PipeBarrier<PIPE_V>();
                            sync_v_to_s();
                        } else {
                            sync_v_to_s();
                            for (uint32_t p = 0; p < run_len; ++p) {
                                candIdx.SetValue(i + p, tmpIdx.GetValue(p));
                            }
                        }
                    } else {
                        // O(run_len log run_len) in-place max-heapsort fallback for vocab > 2^24
                        for (uint32_t start = run_len >> 1; start > 0; --start) {
                            uint32_t root = start - 1u;
                            while (true) {
                                uint32_t left = (root << 1) + 1u;
                                if (left >= run_len) break;
                                uint32_t swap_idx = root;
                                uint32_t root_val = candIdx.GetValue(i + root);
                                uint32_t best_val = root_val;
                                uint32_t l_val = candIdx.GetValue(i + left);
                                if (l_val > best_val) {
                                    swap_idx = left;
                                    best_val = l_val;
                                }
                                uint32_t right = left + 1u;
                                if (right < run_len) {
                                    uint32_t r_val = candIdx.GetValue(i + right);
                                    if (r_val > best_val) {
                                        swap_idx = right;
                                        best_val = r_val;
                                    }
                                }
                                if (swap_idx == root) break;
                                candIdx.SetValue(i + root, best_val);
                                candIdx.SetValue(i + swap_idx, root_val);
                                root = swap_idx;
                            }
                        }
                        for (uint32_t end = run_len - 1u; end > 0; --end) {
                            uint32_t top = candIdx.GetValue(i);
                            uint32_t last = candIdx.GetValue(i + end);
                            candIdx.SetValue(i + end, top);
                            candIdx.SetValue(i, last);
                            uint32_t root = 0;
                            while (true) {
                                uint32_t left = (root << 1) + 1u;
                                if (left >= end) break;
                                uint32_t swap_idx = root;
                                uint32_t root_val = candIdx.GetValue(i + root);
                                uint32_t best_val = root_val;
                                uint32_t l_val = candIdx.GetValue(i + left);
                                if (l_val > best_val) {
                                    swap_idx = left;
                                    best_val = l_val;
                                }
                                uint32_t right = left + 1u;
                                if (right < end) {
                                    uint32_t r_val = candIdx.GetValue(i + right);
                                    if (r_val > best_val) {
                                        swap_idx = right;
                                        best_val = r_val;
                                    }
                                }
                                if (swap_idx == root) break;
                                candIdx.SetValue(i + root, best_val);
                                candIdx.SetValue(i + swap_idx, root_val);
                                root = swap_idx;
                            }
                        }
                    }
                }
            }
            i = j;
        }
    }
    sync_s_to_v();
    float max_v = candVal.GetValue(0);
    float inv_t = 1.0f / temp;
    uint32_t k_al = align_up_u32(k, 8);

    Adds(tmpVal, candVal, -max_v, k_al);
    PipeBarrier<PIPE_V>();
    Muls(tmpVal, tmpVal, inv_t, k_al);
    PipeBarrier<PIPE_V>();
    Exp(tmpVal, tmpVal, k_al);
    PipeBarrier<PIPE_V>();

    ReduceSum<float>(candVal, tmpVal, workBuf, k);
    sync_v_to_s();
    float sum_exp = candVal.GetValue(0);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    Muls(tmpVal, tmpVal, inv_sum, k_al);
    sync_v_to_s();

    // 3. Top-P Nucleus Truncation + Inverse-CDF Sampling in UB
    float cum = 0.0f;
    uint32_t cutoff = 0;
    for (uint32_t i = 0; i < k; ++i) {
        cum += tmpVal.GetValue(i);
        cutoff = i;
        if (cum >= p_thresh) {
            break;
        }
    }
    float mass = (cum > 0.0f) ? cum : 1.0f;
    float target = u_rand * mass;
    float acc = 0.0f;
    uint32_t picked = cutoff;
    for (uint32_t i = 0; i <= cutoff; ++i) {
        acc += tmpVal.GetValue(i);
        if (acc >= target) {
            picked = i;
            break;
        }
    }
    out_tok = static_cast<int32_t>(candIdx.GetValue(picked));
    out_prob = tmpVal.GetValue(picked) / mass;
}

// ============================================================================
// ============================================================================
template <bool INPUT_IS_BF16 = false>
// ============================================================================
// In-Kernel Deterministic Philox4x32-10 PRNG (vLLM-compatible per-request RNG)
// Produces exact uniform float in [0, 1) from (seed, position, draw_index, stream_id, is_drafting).
// Zero external kernel launch, zero extra HBM allocation, batch-permutation invariant.
// ============================================================================
__aicore__ inline float philox4x32_10_uniform(
    uint32_t seed_lo, uint32_t seed_hi,
    uint32_t pos_lo, uint32_t pos_hi,
    uint32_t draw_index, uint32_t stream_id, bool is_drafting) {
    uint64_t pos_u64 = static_cast<uint64_t>(pos_lo) | (static_cast<uint64_t>(pos_hi) << 32);
    if (is_drafting) {
        // Mirror vLLM IS_DRAFTING DRAFT_NOISE_SALT = 1 << 30
        pos_u64 += (1ULL << 30);
    }
    uint32_t c0 = static_cast<uint32_t>(pos_u64 & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(pos_u64 >> 32);
    uint32_t c2 = draw_index;
    uint32_t c3 = stream_id;
    uint32_t k0 = seed_lo;
    uint32_t k1 = seed_hi;

    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    // Top 24 bits -> exact IEEE-754 float in [0, 1 - 2^-24]
    return static_cast<float>(static_cast<int32_t>(c0 >> 8)) * (1.0f / 16777216.0f);
}

__aicore__ inline bool LoadRowSamplingParams(
    uint32_t row_id,
    TBuf<QuePosition::VECCALC>& scalarBuf,
    GlobalTensor<float>& tempGm,
    GlobalTensor<float>& toppGm,
    GlobalTensor<float>& randGm,
    GlobalTensor<uint32_t>& seedsU32Gm,
    GlobalTensor<uint32_t>& posU32Gm,
    GlobalTensor<int32_t>& mapGm,
    uint64_t seed_count,
    uint64_t temperature_count,
    uint64_t top_p_count,
    bool use_internal_rng,
    bool has_mapping,
    bool index_params_by_mapping,
    uint32_t rng_draw_index,
    uint32_t rng_stream_id,
    bool is_drafting,
    float& t_val,
    float& p_val,
    float& u_val) {
    LocalTensor<float> scF = scalarBuf.Get<float>();
    LocalTensor<int32_t> scI = scalarBuf.Get<int32_t>();
    LocalTensor<uint32_t> scU = scalarBuf.Get<uint32_t>();

    // Ensure any prior Scalar writes to scalarBuf (e.g. previous row output store) complete before MTE2
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

    DataCopyExtParams cp4{1, 4, 0, 0, 0};
    DataCopyExtParams cp8{1, 8, 0, 0, 0};
    DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
    DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padU{false, 0, 0, 0u};

    int32_t req_idx = static_cast<int32_t>(row_id);
    if (has_mapping) {
        // Slot 0 (offset 0)
        DataCopyPad(scI, mapGm[static_cast<uint64_t>(row_id)], cp4, padI);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        req_idx = scI.GetValue(0);
    }
    if (req_idx < 0) {
        // Invalid/padded request slot (mirrors vLLM is_valid_req = req_state_idx >= 0 -> greedy)
        t_val = 0.0f;
        p_val = 1.0f;
        u_val = 0.0f;
        return true;
    }

    uint64_t u_req = static_cast<uint64_t>(req_idx);
    uint64_t param_idx = index_params_by_mapping ? u_req : static_cast<uint64_t>(row_id);
    if (param_idx >= temperature_count || param_idx >= top_p_count) {
        return false;
    }
    if (use_internal_rng && u_req >= seed_count) {
        return false;
    }

    // Issue all remaining loads into disjoint 32-byte UB slots (offsets 8, 16, 24, 32)
    // and wait on a single MTE2_S barrier (eliminates S->MTE2 WAR hazards & cuts latency).
    DataCopyPad(scF[8], tempGm[param_idx], cp4, padF);
    DataCopyPad(scF[16], toppGm[param_idx], cp4, padF);
    if (use_internal_rng) {
        DataCopyPad(scU[24], seedsU32Gm[u_req * 2ULL], cp8, padU);
        DataCopyPad(scU[32], posU32Gm[static_cast<uint64_t>(row_id) * 2ULL], cp8, padU);
    } else {
        DataCopyPad(scF[24], randGm[static_cast<uint64_t>(row_id)], cp4, padF);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    t_val = scF.GetValue(8);
    p_val = scF.GetValue(16);
    if (use_internal_rng) {
        if (t_val <= 0.0f) {
            u_val = 0.0f;
        } else {
            uint32_t seed_lo = scU.GetValue(24);
            uint32_t seed_hi = scU.GetValue(25);
            uint32_t pos_lo = scU.GetValue(32);
            uint32_t pos_hi = scU.GetValue(33);
            u_val = philox4x32_10_uniform(
                seed_lo, seed_hi, pos_lo, pos_hi,
                rng_draw_index, rng_stream_id, is_drafting);
        }
    } else {
        u_val = scF.GetValue(24);
    }
    return true;
}

__aicore__ inline bool LoadRowTopK(
    uint32_t row_id,
    TBuf<QuePosition::VECCALC>& scalarBuf,
    GlobalTensor<int32_t>& topkGm,
    GlobalTensor<int32_t>& mapGm,
    uint32_t max_k,
    uint64_t seed_count,
    uint64_t temperature_count,
    uint64_t top_p_count,
    uint64_t top_k_count,
    bool use_internal_rng,
    bool has_per_row_topk,
    bool has_mapping,
    bool index_params_by_mapping,
    uint32_t& out_row_k) {
    LocalTensor<int32_t> scI = scalarBuf.Get<int32_t>();
    int32_t req_idx = static_cast<int32_t>(row_id);
    if (has_mapping) {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        DataCopyExtParams cp4{1, 4, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyPad(scI, mapGm[static_cast<uint64_t>(row_id)], cp4, padI);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        req_idx = scI.GetValue(0);
    }
    if (req_idx < 0) {
        out_row_k = has_per_row_topk ? 1u : max_k;
        return true;
    }

    uint64_t u_req = static_cast<uint64_t>(req_idx);
    uint64_t param_idx = index_params_by_mapping ? u_req : static_cast<uint64_t>(row_id);
    if (param_idx >= temperature_count || param_idx >= top_p_count) {
        out_row_k = 1u;
        return false;
    }
    if (use_internal_rng && u_req >= seed_count) {
        out_row_k = 1u;
        return false;
    }
    if (!has_per_row_topk) {
        out_row_k = max_k;
        return true;
    }
    if (param_idx >= top_k_count) {
        out_row_k = 1u;
        return false;
    }

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    DataCopyExtParams cp4{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
    DataCopyPad(scI[40], topkGm[param_idx], cp4, padI);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    int32_t raw_k = scI.GetValue(40);
    if (raw_k < 1) {
        out_row_k = 1u;
        return true;
    }
    uint32_t uk = static_cast<uint32_t>(raw_k);
    out_row_k = (uk > max_k) ? max_k : uk;
    return true;
}

template <bool INPUT_IS_BF16>
class DsSampleKernel {
public:
    static constexpr uint32_t BLOCK_SIZE = 4096;
    static constexpr uint32_t CAND_CAP = 6144;
    static constexpr uint32_t TMP_CAP = CAND_CAP + 32;

    __aicore__ inline void Init(GM_ADDR logits_gm, GM_ADDR temp_gm, GM_ADDR topp_gm, GM_ADDR rand_gm,
                                GM_ADDR seeds_gm, GM_ADDR pos_gm, GM_ADDR map_gm, GM_ADDR topk_gm,
                                GM_ADDR out_tok_gm, GM_ADDR out_prob_gm,
                                GM_ADDR ws_val_gm, GM_ADDR ws_idx_gm,
                                uint32_t batch_size, uint32_t vocab_size, uint32_t top_k,
                                uint32_t splits, uint32_t filtered_cap, uint32_t is_stage1_to_ws_u,
                                uint64_t seed_count, uint64_t temperature_count,
                                uint64_t top_p_count, uint64_t top_k_count,
                                uint32_t rng_draw_index, uint32_t rng_stream_id, uint32_t rng_flags) {
        this->batch_size = batch_size;
        this->vocab_size = vocab_size;
        this->k = top_k;
        this->splits = splits;
        this->filtered_cap = filtered_cap;
        this->is_stage1_to_ws = (is_stage1_to_ws_u != 0u);
        this->seed_count = seed_count;
        this->temperature_count = temperature_count;
        this->top_p_count = top_p_count;
        this->top_k_count = top_k_count;
        this->rng_draw_index = rng_draw_index;
        this->rng_stream_id = rng_stream_id;
        this->use_internal_rng = ((rng_flags & 1u) != 0u);
        this->has_mapping = ((rng_flags & 2u) != 0u);
        this->index_params_by_mapping = ((rng_flags & 4u) != 0u);
        this->is_drafting = ((rng_flags & 8u) != 0u);
        this->has_per_row_topk = ((rng_flags & 16u) != 0u);
        this->out_int64 = ((rng_flags & 32u) != 0u);

        if constexpr (INPUT_IS_BF16) {
            inGmBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_gm));
        } else {
            inGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_gm));
        }
        if (this->has_mapping) {
            mapGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(map_gm));
        }
        if (this->has_per_row_topk) {
            topkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_gm));
        }
        if (this->is_stage1_to_ws) {
            wsValGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_val_gm));
            wsIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ws_idx_gm));
        } else {
            tempGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(temp_gm));
            toppGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topp_gm));
            if (this->use_internal_rng) {
                seedsU32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(seeds_gm));
                posU32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(pos_gm));
            } else {
                randGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rand_gm));
            }
            outTokGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tok_gm));
            outProbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_prob_gm));
        }
        pipe.InitBuffer(inBuf0, BLOCK_SIZE * sizeof(float));
        pipe.InitBuffer(inBuf1, BLOCK_SIZE * sizeof(float));
        if constexpr (INPUT_IS_BF16) {
            pipe.InitBuffer(bf16InBuf0, BLOCK_SIZE * sizeof(bfloat16_t));
            pipe.InitBuffer(bf16InBuf1, BLOCK_SIZE * sizeof(bfloat16_t));
        }
        pipe.InitBuffer(candValBuf, CAND_CAP * sizeof(float));
        pipe.InitBuffer(candIdxBuf, CAND_CAP * sizeof(uint32_t));
        pipe.InitBuffer(tmpValBuf, TMP_CAP * sizeof(float));
        pipe.InitBuffer(tmpIdxBuf, TMP_CAP * sizeof(uint32_t));
        pipe.InitBuffer(iotaBuf, BLOCK_SIZE * sizeof(int32_t));
        pipe.InitBuffer(blkIdxBuf, BLOCK_SIZE * sizeof(int32_t));
        pipe.InitBuffer(maskBuf, 1024);
        pipe.InitBuffer(scalarBuf, 256);
    }

    __aicore__ inline void ProcessTask(uint32_t row_id, uint32_t split_id, LocalTensor<int32_t>& iota) {
        LocalTensor<float> in0 = inBuf0.Get<float>();
        LocalTensor<float> in1 = inBuf1.Get<float>();
        LocalTensor<float> candVal = candValBuf.Get<float>();
        LocalTensor<uint32_t> candIdx = candIdxBuf.Get<uint32_t>();
        LocalTensor<float> tmpVal = tmpValBuf.Get<float>();
        LocalTensor<uint32_t> tmpIdx = tmpIdxBuf.Get<uint32_t>();
        LocalTensor<int32_t> blkIdx = blkIdxBuf.Get<int32_t>();
        LocalTensor<uint8_t> maskU8 = maskBuf.Get<uint8_t>();
        LocalTensor<uint32_t> maskU32 = maskU8.ReinterpretCast<uint32_t>();

        uint32_t row_k = k;
        bool row_valid = LoadRowTopK(
            row_id, scalarBuf, topkGm, mapGm, k,
            seed_count, temperature_count, top_p_count, top_k_count,
            use_internal_rng, has_per_row_topk, has_mapping, index_params_by_mapping, row_k);
        if (!row_valid) {
            if (!is_stage1_to_ws) {
                StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, -1, 0.0f);
            }
            return;
        }

        uint64_t row_base = static_cast<uint64_t>(row_id) * static_cast<uint64_t>(vocab_size);
        uint32_t base_chunk = vocab_size / splits;
        uint32_t rem = vocab_size % splits;
        uint32_t chunk_start = split_id * base_chunk + (split_id < rem ? split_id : rem);
        uint32_t chunk_len = base_chunk + (split_id < rem ? 1u : 0u);

        uint32_t candCnt = 0;
        float threshold = neg_inf_exact();
        uint32_t threshold_idx = INVALID_TOKEN_ID;
        bool has_threshold = false;
        float pad_val = neg_inf_exact();
        GatherMaskParams gmParams{1, 1, 8, 8};

        if (chunk_len <= CAND_CAP) {
            uint32_t loaded = 0;
            while (loaded < chunk_len) {
                uint32_t cnt = chunk_len - loaded;
                if (cnt > BLOCK_SIZE) cnt = BLOCK_SIZE;
                uint64_t gm_off = row_base + static_cast<uint64_t>(chunk_start) + static_cast<uint64_t>(loaded);
                if constexpr (INPUT_IS_BF16) {
                    LocalTensor<bfloat16_t> b0 = bf16InBuf0.Get<bfloat16_t>();
                    load_gm_to_ub(b0, inGmBf16, gm_off, cnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(in0, b0, RoundMode::CAST_NONE, align_up_u32(cnt, 16));
                    PipeBarrier<PIPE_V>();
                } else {
                    load_gm_to_ub(in0, inGm, gm_off, cnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                uint32_t al = align_up_u32(cnt, 8);
                DataCopy(candVal[loaded], in0, al);
                Adds(blkIdx, iota, static_cast<int32_t>(chunk_start + loaded), al);
                PipeBarrier<PIPE_V>();
                DataCopy(candIdx[loaded], blkIdx.ReinterpretCast<uint32_t>(), al);
                PipeBarrier<PIPE_V>();
                loaded += cnt;
            }
            candCnt = chunk_len;
            if (candCnt > row_k) {
                CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                  threshold, threshold_idx, false);
            }
        } else {
            uint32_t num_pages = (chunk_len + BLOCK_SIZE - 1u) / BLOCK_SIZE;
            uint32_t stride = choose_coprime_stride(num_pages);
            uint32_t cur_pid = 0u;
            uint32_t nxt_pid = cur_pid + stride;
            if (nxt_pid >= num_pages) nxt_pid -= num_pages;

            // Prefetch page 0
            uint32_t p0_off = cur_pid * BLOCK_SIZE;
            uint32_t p0_len = chunk_len - p0_off;
            if (p0_len > BLOCK_SIZE) p0_len = BLOCK_SIZE;
            uint64_t p0_gm_off = row_base + static_cast<uint64_t>(chunk_start) + static_cast<uint64_t>(p0_off);
            if constexpr (INPUT_IS_BF16) {
                LocalTensor<bfloat16_t> b0 = bf16InBuf0.Get<bfloat16_t>();
                load_gm_to_ub(b0, inGmBf16, p0_gm_off, p0_len);
            } else {
                load_gm_to_ub(in0, inGm, p0_gm_off, p0_len);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t lp = 0; lp < num_pages; ++lp) {
                uint32_t cur_slot = lp & 1u;
                event_t ev_cur = (cur_slot == 0) ? EVENT_ID0 : EVENT_ID1;
                event_t ev_nxt = (cur_slot == 0) ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<float>& curBuf = (cur_slot == 0) ? in0 : in1;
                LocalTensor<float>& nxtBuf = (cur_slot == 0) ? in1 : in0;

                uint32_t p_off = cur_pid * BLOCK_SIZE;
                uint32_t p_len = chunk_len - p_off;
                if (p_len > BLOCK_SIZE) p_len = BLOCK_SIZE;

                if (lp + 1 < num_pages) {
                    if (lp >= 1) {
                        WaitFlag<HardEvent::V_MTE2>(ev_nxt);
                    }
                    uint32_t np_off = nxt_pid * BLOCK_SIZE;
                    uint32_t np_len = chunk_len - np_off;
                    if (np_len > BLOCK_SIZE) np_len = BLOCK_SIZE;
                    uint64_t np_gm_off = row_base + static_cast<uint64_t>(chunk_start) + static_cast<uint64_t>(np_off);
                    if constexpr (INPUT_IS_BF16) {
                        LocalTensor<bfloat16_t> bn = (cur_slot == 0) ? bf16InBuf1.Get<bfloat16_t>() : bf16InBuf0.Get<bfloat16_t>();
                        load_gm_to_ub(bn, inGmBf16, np_gm_off, np_len);
                    } else {
                        load_gm_to_ub(nxtBuf, inGm, np_gm_off, np_len);
                    }
                    SetFlag<HardEvent::MTE2_V>(ev_nxt);
                }

                WaitFlag<HardEvent::MTE2_V>(ev_cur);

                if constexpr (INPUT_IS_BF16) {
                    LocalTensor<bfloat16_t> bc = (cur_slot == 0) ? bf16InBuf0.Get<bfloat16_t>() : bf16InBuf1.Get<bfloat16_t>();
                    Cast(curBuf, bc, RoundMode::CAST_NONE, align_up_u32(p_len, 16));
                    PipeBarrier<PIPE_V>();
                }

                if (!has_threshold) {
                    uint32_t al = align_up_u32(p_len, 8);
                    uint32_t dst_off = align_up_u32(candCnt, 8);
                    if (candCnt < dst_off) {
                        sync_v_to_s();
                        for (uint32_t g = candCnt; g < dst_off; ++g) {
                            candVal.SetValue(g, pad_val);
                            candIdx.SetValue(g, INVALID_TOKEN_ID);
                        }
                        sync_s_to_v();
                        candCnt = dst_off;
                    }
                    DataCopy(candVal[candCnt], curBuf, al);
                    Adds(blkIdx, iota, static_cast<int32_t>(chunk_start + p_off), al);
                    PipeBarrier<PIPE_V>();
                    DataCopy(candIdx[candCnt], blkIdx.ReinterpretCast<uint32_t>(), al);
                    PipeBarrier<PIPE_V>();
                    candCnt += p_len;
                    if (candCnt > row_k) {
                        CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                          threshold, threshold_idx, false);
                        has_threshold = true;
                    }
                } else {
                    uint32_t cmp_len = align_up_u32(p_len, 64);
                    uint32_t aligned_cand = align_up_u32(candCnt, 8);
                    if (aligned_cand + cmp_len > CAND_CAP) {
                        CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                          threshold, threshold_idx, true);
                        aligned_cand = align_up_u32(candCnt, 8);
                    }
                    if (p_len < cmp_len) {
                        sync_v_to_s();
                        for (uint32_t i = p_len; i < cmp_len; ++i) {
                            curBuf.SetValue(i, pad_val);
                        }
                        sync_s_to_v();
                    }
                    // If this page contains token IDs smaller than threshold_idx, equal-logit ties
                    // can displace the current cutoff candidate under (-logit, token_id) order.
                    uint32_t page_start = chunk_start + p_off;
                    if (page_start < threshold_idx) {
                        CompareScalar(maskU8, curBuf, threshold, CMPMODE::GE, cmp_len);
                    } else {
                        CompareScalar(maskU8, curBuf, threshold, CMPMODE::GT, cmp_len);
                    }
                    PipeBarrier<PIPE_V>();
                    if (candCnt < aligned_cand) {
                        sync_v_to_s();
                        for (uint32_t g = candCnt; g < aligned_cand; ++g) {
                            candVal.SetValue(g, pad_val);
                            candIdx.SetValue(g, INVALID_TOKEN_ID);
                        }
                        sync_s_to_v();
                        candCnt = aligned_cand;
                    }
                    uint64_t rsvdCnt = 0;
                    GatherMask(candVal[candCnt], curBuf, maskU32, true, cmp_len, gmParams, rsvdCnt);
                    PipeBarrier<PIPE_V>();
                    if (rsvdCnt > 0) {
                        Adds(blkIdx, iota, static_cast<int32_t>(page_start), cmp_len);
                        PipeBarrier<PIPE_V>();
                        if (p_len < cmp_len) {
                            sync_v_to_s();
                            for (uint32_t i = p_len; i < cmp_len; ++i) {
                                blkIdx.SetValue(i, static_cast<int32_t>(INVALID_TOKEN_ID));
                            }
                            sync_s_to_v();
                        }
                        uint64_t rsvdIdx = 0;
                        GatherMask(candIdx[candCnt], blkIdx.ReinterpretCast<uint32_t>(), maskU32, true, cmp_len, gmParams, rsvdIdx);
                        PipeBarrier<PIPE_V>();
                        candCnt += static_cast<uint32_t>(rsvdCnt);
                        if (candCnt >= row_k + filtered_cap) {
                            CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                              threshold, threshold_idx, true);
                        }
                    }
                }

                SetFlag<HardEvent::V_MTE2>(ev_cur);

                cur_pid = nxt_pid;
                nxt_pid += stride;
                if (nxt_pid >= num_pages) nxt_pid -= num_pages;
            }

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (num_pages >= 2) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            if (candCnt > row_k) {
                CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                  threshold, threshold_idx, has_threshold);
            }
        }

        if (is_stage1_to_ws) {
            uint64_t out_off =
                (static_cast<uint64_t>(row_id) * static_cast<uint64_t>(splits) + static_cast<uint64_t>(split_id)) *
                static_cast<uint64_t>(k);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            store_ub_to_gm(wsValGm, candVal, out_off, row_k);
            store_ub_to_gm(wsIdxGm, candIdx, out_off, row_k);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        } else {
            // Load per-row temp, top_p, and uniform (external or in-kernel Philox4x32-10)
            float t_val = 0.0f, p_val = 1.0f, u_val = 0.0f;
            bool params_valid = LoadRowSamplingParams(
                row_id, scalarBuf, tempGm, toppGm, randGm, seedsU32Gm, posU32Gm, mapGm,
                seed_count, temperature_count, top_p_count,
                use_internal_rng, has_mapping, index_params_by_mapping,
                rng_draw_index, rng_stream_id, is_drafting,
                t_val, p_val, u_val);
            if (!params_valid) {
                StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, -1, 0.0f);
                return;
            }
            int32_t tok = 0;
            float prob = 1.0f;
            auto workF = blkIdx.ReinterpretCast<float>();
            SampleFromTopKInUB(candVal, candIdx, tmpVal, tmpIdx, workF,
                               row_k, t_val, p_val, u_val, tok, prob);
            StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, tok, prob);
        }
    }

    __aicore__ inline void Process() {
        uint32_t core_id = GetBlockIdx();
        uint32_t num_cores = GetBlockNum();
        uint64_t total_tasks = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(splits);

        LocalTensor<int32_t> iota = iotaBuf.Get<int32_t>();
        CreateVecIndex(iota, static_cast<int32_t>(0), BLOCK_SIZE);
        PipeBarrier<PIPE_V>();

        for (uint64_t task = static_cast<uint64_t>(core_id); task < total_tasks;
             task += static_cast<uint64_t>(num_cores)) {
            uint32_t row_id = static_cast<uint32_t>(task / static_cast<uint64_t>(splits));
            uint32_t split_id = static_cast<uint32_t>(task % static_cast<uint64_t>(splits));
            ProcessTask(row_id, split_id, iota);
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> inBuf0, inBuf1;
    TBuf<QuePosition::VECCALC> bf16InBuf0, bf16InBuf1;
    TBuf<QuePosition::VECCALC> candValBuf, candIdxBuf;
    TBuf<QuePosition::VECCALC> tmpValBuf, tmpIdxBuf;
    TBuf<QuePosition::VECCALC> iotaBuf, blkIdxBuf;
    TBuf<QuePosition::VECCALC> maskBuf, scalarBuf;

    GlobalTensor<float> inGm, wsValGm, tempGm, toppGm, randGm, outProbGm;
    GlobalTensor<bfloat16_t> inGmBf16;
    GlobalTensor<uint32_t> wsIdxGm, seedsU32Gm, posU32Gm;
    GlobalTensor<int32_t> outTokGm, mapGm, topkGm;

    uint32_t batch_size = 0, vocab_size = 0, k = 0, splits = 1, filtered_cap = 1024;
    uint64_t seed_count = 0, temperature_count = 0, top_p_count = 0, top_k_count = 0;
    uint32_t rng_draw_index = 0, rng_stream_id = 0;
    bool is_stage1_to_ws = false, use_internal_rng = false, has_mapping = false;
    bool index_params_by_mapping = false, is_drafting = false, has_per_row_topk = false, out_int64 = false;
};

// ============================================================================
// DS-Sample Stage 2 Merge + In-UB Softmax + Top-P + Sampling
// ============================================================================
class DsSampleMergeKernel {
public:
    static constexpr uint32_t MERGE_BLK = 2048;
    static constexpr uint32_t CAND_CAP = 6144;
    static constexpr uint32_t TMP_CAP = CAND_CAP + 32;

    __aicore__ inline void Init(GM_ADDR ws_val_gm, GM_ADDR ws_idx_gm,
                                GM_ADDR temp_gm, GM_ADDR topp_gm, GM_ADDR rand_gm,
                                GM_ADDR seeds_gm, GM_ADDR pos_gm, GM_ADDR map_gm, GM_ADDR topk_gm,
                                GM_ADDR out_tok_gm, GM_ADDR out_prob_gm,
                                uint32_t batch_size, uint32_t splits, uint32_t top_k,
                                uint64_t seed_count, uint64_t temperature_count,
                                uint64_t top_p_count, uint64_t top_k_count,
                                uint32_t rng_draw_index, uint32_t rng_stream_id, uint32_t rng_flags) {
        this->batch_size = batch_size;
        this->splits = splits;
        this->total_cands = splits * top_k;
        this->k = top_k;
        this->seed_count = seed_count;
        this->temperature_count = temperature_count;
        this->top_p_count = top_p_count;
        this->top_k_count = top_k_count;
        this->rng_draw_index = rng_draw_index;
        this->rng_stream_id = rng_stream_id;
        this->use_internal_rng = ((rng_flags & 1u) != 0u);
        this->has_mapping = ((rng_flags & 2u) != 0u);
        this->index_params_by_mapping = ((rng_flags & 4u) != 0u);
        this->is_drafting = ((rng_flags & 8u) != 0u);
        this->has_per_row_topk = ((rng_flags & 16u) != 0u);
        this->out_int64 = ((rng_flags & 32u) != 0u);

        wsValGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_val_gm));
        wsIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ws_idx_gm));
        tempGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(temp_gm));
        toppGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topp_gm));
        if (this->use_internal_rng) {
            seedsU32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(seeds_gm));
            posU32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(pos_gm));
        } else {
            randGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rand_gm));
        }
        if (this->has_mapping) {
            mapGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(map_gm));
        }
        if (this->has_per_row_topk) {
            topkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_gm));
        }
        outTokGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tok_gm));
        outProbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_prob_gm));

        pipe.InitBuffer(inValBuf, MERGE_BLK * sizeof(float));
        pipe.InitBuffer(inIdxBuf, MERGE_BLK * sizeof(uint32_t));
        pipe.InitBuffer(candValBuf, CAND_CAP * sizeof(float));
        pipe.InitBuffer(candIdxBuf, CAND_CAP * sizeof(uint32_t));
        pipe.InitBuffer(tmpValBuf, TMP_CAP * sizeof(float));
        pipe.InitBuffer(tmpIdxBuf, TMP_CAP * sizeof(uint32_t));
        pipe.InitBuffer(workBuf, 2048 * sizeof(float));
        pipe.InitBuffer(maskBuf, 1024);
        pipe.InitBuffer(scalarBuf, 256);
    }

    __aicore__ inline void ProcessRow(uint32_t row_id) {
        LocalTensor<float> inVal = inValBuf.Get<float>();
        LocalTensor<uint32_t> inIdx = inIdxBuf.Get<uint32_t>();
        LocalTensor<float> candVal = candValBuf.Get<float>();
        LocalTensor<uint32_t> candIdx = candIdxBuf.Get<uint32_t>();
        LocalTensor<float> tmpVal = tmpValBuf.Get<float>();
        LocalTensor<uint32_t> tmpIdx = tmpIdxBuf.Get<uint32_t>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<uint8_t> maskU8 = maskBuf.Get<uint8_t>();
        uint32_t row_k = k;
        bool row_valid = LoadRowTopK(
            row_id, scalarBuf, topkGm, mapGm, k,
            seed_count, temperature_count, top_p_count, top_k_count,
            use_internal_rng, has_per_row_topk, has_mapping, index_params_by_mapping, row_k);
        if (!row_valid) {
            StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, -1, 0.0f);
            return;
        }
        uint64_t base = static_cast<uint64_t>(row_id) * static_cast<uint64_t>(total_cands);
        uint32_t candCnt = 0;
        float threshold = neg_inf_exact();
        uint32_t threshold_idx = INVALID_TOKEN_ID;
        bool has_thr = false;
        float pad_val = neg_inf_exact();

        if (!has_per_row_topk) {
            uint32_t offset = 0;
            while (offset < total_cands) {
                uint32_t cnt = total_cands - offset;
                if (cnt > MERGE_BLK) cnt = MERGE_BLK;
                load_gm_to_ub(inVal, wsValGm, base + static_cast<uint64_t>(offset), cnt);
                load_gm_to_ub(inIdx, wsIdxGm, base + static_cast<uint64_t>(offset), cnt);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                uint32_t aligned_cand = align_up_u32(candCnt, 8);
                if (aligned_cand + cnt > CAND_CAP) {
                    CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                      threshold, threshold_idx, has_thr);
                    has_thr = true;
                    aligned_cand = align_up_u32(candCnt, 8);
                }
                if (candCnt < aligned_cand) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t g = candCnt; g < aligned_cand; ++g) {
                        candVal.SetValue(g, pad_val);
                        candIdx.SetValue(g, INVALID_TOKEN_ID);
                    }
                    sync_s_to_v();
                    candCnt = aligned_cand;
                }
                uint32_t al = align_up_u32(cnt, 8);
                DataCopy(candVal[candCnt], inVal, al);
                DataCopy(candIdx[candCnt], inIdx, al);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                candCnt += cnt;
                offset += cnt;
            }
        } else {
            for (uint32_t s = 0; s < splits; ++s) {
                uint64_t split_off = base + static_cast<uint64_t>(s) * static_cast<uint64_t>(k);
                load_gm_to_ub(inVal, wsValGm, split_off, row_k);
                load_gm_to_ub(inIdx, wsIdxGm, split_off, row_k);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                uint32_t aligned_cand = align_up_u32(candCnt, 8);
                if (aligned_cand + row_k > CAND_CAP) {
                    CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                                      threshold, threshold_idx, has_thr);
                    has_thr = true;
                    aligned_cand = align_up_u32(candCnt, 8);
                }
                if (candCnt < aligned_cand) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t g = candCnt; g < aligned_cand; ++g) {
                        candVal.SetValue(g, pad_val);
                        candIdx.SetValue(g, INVALID_TOKEN_ID);
                    }
                    sync_s_to_v();
                    candCnt = aligned_cand;
                }
                uint32_t al = align_up_u32(row_k, 8);
                DataCopy(candVal[candCnt], inVal, al);
                DataCopy(candIdx[candCnt], inIdx, al);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                candCnt += row_k;
            }
        }
        if (candCnt > row_k) {
            CompactLinearFp32(candVal, candIdx, tmpVal, tmpIdx, maskU8, candCnt, row_k,
                              threshold, threshold_idx, has_thr);
        }
        float t_val = 0.0f, p_val = 1.0f, u_val = 0.0f;
        bool params_valid = LoadRowSamplingParams(
            row_id, scalarBuf, tempGm, toppGm, randGm, seedsU32Gm, posU32Gm, mapGm,
            seed_count, temperature_count, top_p_count,
            use_internal_rng, has_mapping, index_params_by_mapping,
            rng_draw_index, rng_stream_id, is_drafting,
            t_val, p_val, u_val);
        if (!params_valid) {
            StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, -1, 0.0f);
            return;
        }

        int32_t tok = 0;
        float prob = 1.0f;
        SampleFromTopKInUB(candVal, candIdx, tmpVal, tmpIdx, work, row_k, t_val, p_val, u_val, tok, prob);
        StoreRowOutput(row_id, scalarBuf, outTokGm, outProbGm, out_int64, tok, prob);
    }

    __aicore__ inline void Process() {
        uint32_t core_id = GetBlockIdx();
        uint32_t num_cores = GetBlockNum();
        for (uint32_t r = core_id; r < batch_size; r += num_cores) {
            ProcessRow(r);
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> inValBuf, inIdxBuf;
    TBuf<QuePosition::VECCALC> candValBuf, candIdxBuf;
    TBuf<QuePosition::VECCALC> tmpValBuf, tmpIdxBuf;
    TBuf<QuePosition::VECCALC> workBuf, maskBuf, scalarBuf;

    GlobalTensor<float> wsValGm, tempGm, toppGm, randGm, outProbGm;
    GlobalTensor<uint32_t> wsIdxGm, seedsU32Gm, posU32Gm;
    GlobalTensor<int32_t> outTokGm, mapGm, topkGm;

    uint32_t batch_size = 0, splits = 1, total_cands = 0, k = 0;
    uint64_t seed_count = 0, temperature_count = 0, top_p_count = 0, top_k_count = 0;
    uint32_t rng_draw_index = 0, rng_stream_id = 0;
    bool use_internal_rng = false, has_mapping = false;
    bool index_params_by_mapping = false, is_drafting = false, has_per_row_topk = false, out_int64 = false;
};

}  // namespace sample

}  // namespace ds_topk

__global__ __aicore__ void ds_sample_fp32_kernel(
    GM_ADDR logits, GM_ADDR temp, GM_ADDR topp, GM_ADDR rand,
    GM_ADDR seeds, GM_ADDR pos, GM_ADDR mapping, GM_ADDR topk,
    GM_ADDR out_tok, GM_ADDR out_prob, GM_ADDR ws_val, GM_ADDR ws_idx,
    uint32_t batch_size, uint32_t vocab_size, uint32_t top_k,
    uint32_t splits, uint32_t filtered_cap, uint32_t is_ws,
    uint64_t seed_count, uint64_t temperature_count, uint64_t top_p_count, uint64_t top_k_count,
    uint32_t rng_draw_index, uint32_t rng_stream_id, uint32_t rng_flags) {
    ds_topk::sample::DsSampleKernel<false> op;
    op.Init(logits, temp, topp, rand, seeds, pos, mapping, topk, out_tok, out_prob, ws_val, ws_idx,
            batch_size, vocab_size, top_k, splits, filtered_cap, is_ws,
            seed_count, temperature_count, top_p_count, top_k_count,
            rng_draw_index, rng_stream_id, rng_flags);
    op.Process();
}

__global__ __aicore__ void ds_sample_bf16_kernel(
    GM_ADDR logits, GM_ADDR temp, GM_ADDR topp, GM_ADDR rand,
    GM_ADDR seeds, GM_ADDR pos, GM_ADDR mapping, GM_ADDR topk,
    GM_ADDR out_tok, GM_ADDR out_prob, GM_ADDR ws_val, GM_ADDR ws_idx,
    uint32_t batch_size, uint32_t vocab_size, uint32_t top_k,
    uint32_t splits, uint32_t filtered_cap, uint32_t is_ws,
    uint64_t seed_count, uint64_t temperature_count, uint64_t top_p_count, uint64_t top_k_count,
    uint32_t rng_draw_index, uint32_t rng_stream_id, uint32_t rng_flags) {
    ds_topk::sample::DsSampleKernel<true> op;
    op.Init(logits, temp, topp, rand, seeds, pos, mapping, topk, out_tok, out_prob, ws_val, ws_idx,
            batch_size, vocab_size, top_k, splits, filtered_cap, is_ws,
            seed_count, temperature_count, top_p_count, top_k_count,
            rng_draw_index, rng_stream_id, rng_flags);
    op.Process();
}

__global__ __aicore__ void ds_sample_merge_kernel(
    GM_ADDR ws_val, GM_ADDR ws_idx, GM_ADDR temp, GM_ADDR topp, GM_ADDR rand,
    GM_ADDR seeds, GM_ADDR pos, GM_ADDR mapping, GM_ADDR topk,
    GM_ADDR out_tok, GM_ADDR out_prob,
    uint32_t batch_size, uint32_t splits, uint32_t top_k,
    uint64_t seed_count, uint64_t temperature_count, uint64_t top_p_count, uint64_t top_k_count,
    uint32_t rng_draw_index, uint32_t rng_stream_id, uint32_t rng_flags) {
    ds_topk::sample::DsSampleMergeKernel op;
    op.Init(ws_val, ws_idx, temp, topp, rand, seeds, pos, mapping, topk, out_tok, out_prob,
            batch_size, splits, top_k,
            seed_count, temperature_count, top_p_count, top_k_count,
            rng_draw_index, rng_stream_id, rng_flags);
    op.Process();
}

namespace ds_topk {

void launch_ds_sample(const SampleLaunchParams& p) {
    uint64_t total_tasks = static_cast<uint64_t>(p.batch_size) * static_cast<uint64_t>(p.splits);
    uint32_t block_dim =
        (total_tasks < static_cast<uint64_t>(sample::NUM_AIV)) ? static_cast<uint32_t>(total_tasks) : sample::NUM_AIV;
    GM_ADDR in_ptr   = (GM_ADDR)(const_cast<void*>(p.logits));
    GM_ADDR t_ptr    = (GM_ADDR)(const_cast<float*>(p.temperatures));
    GM_ADDR p_ptr    = (GM_ADDR)(const_cast<float*>(p.top_p));
    GM_ADDR u_ptr    = (GM_ADDR)(const_cast<float*>(p.uniform));
    GM_ADDR s_ptr    = (GM_ADDR)(const_cast<int64_t*>(p.seeds));
    GM_ADDR pos_ptr  = (GM_ADDR)(const_cast<int64_t*>(p.positions));
    GM_ADDR map_ptr  = (GM_ADDR)(const_cast<int32_t*>(p.expanded_idx_mapping));
    GM_ADDR topk_ptr = (GM_ADDR)(const_cast<int32_t*>(p.top_k_per_row));
    GM_ADDR ot_ptr   = (GM_ADDR)(p.out_token_ids);
    GM_ADDR op_ptr   = (GM_ADDR)(p.out_probs);
    GM_ADDR wv_ptr   = (GM_ADDR)(p.ws_values);
    GM_ADDR wi_ptr   = (GM_ADDR)(p.ws_indices);

    uint32_t rng_flags = 0u;
    if (p.use_internal_rng) rng_flags |= 1u;
    if (p.expanded_idx_mapping != nullptr) rng_flags |= 2u;
    if (p.index_params_by_mapping) rng_flags |= 4u;
    if (p.is_drafting) rng_flags |= 8u;
    if (p.top_k_per_row != nullptr) rng_flags |= 16u;
    if (p.out_int64) rng_flags |= 32u;

    if (p.splits == 1) {
        if (p.is_bf16) {
            ds_sample_bf16_kernel<<<block_dim, nullptr, p.stream>>>(
                in_ptr, t_ptr, p_ptr, u_ptr, s_ptr, pos_ptr, map_ptr, topk_ptr,
                ot_ptr, op_ptr, nullptr, nullptr,
                p.batch_size, p.vocab_size, p.top_k, 1, p.filtered_cap, 0u,
                p.seed_count, p.temperature_count, p.top_p_count, p.top_k_count,
                p.rng_draw_index, p.rng_stream_id, rng_flags);
        } else {
            ds_sample_fp32_kernel<<<block_dim, nullptr, p.stream>>>(
                in_ptr, t_ptr, p_ptr, u_ptr, s_ptr, pos_ptr, map_ptr, topk_ptr,
                ot_ptr, op_ptr, nullptr, nullptr,
                p.batch_size, p.vocab_size, p.top_k, 1, p.filtered_cap, 0u,
                p.seed_count, p.temperature_count, p.top_p_count, p.top_k_count,
                p.rng_draw_index, p.rng_stream_id, rng_flags);
        }
    } else {
        uint32_t merge_dim = (p.batch_size < sample::NUM_AIV) ? p.batch_size : sample::NUM_AIV;
        if (p.is_bf16) {
            ds_sample_bf16_kernel<<<block_dim, nullptr, p.stream>>>(
                in_ptr, t_ptr, p_ptr, u_ptr, s_ptr, pos_ptr, map_ptr, topk_ptr,
                ot_ptr, op_ptr, wv_ptr, wi_ptr,
                p.batch_size, p.vocab_size, p.top_k, p.splits, p.filtered_cap, 1u,
                p.seed_count, p.temperature_count, p.top_p_count, p.top_k_count,
                p.rng_draw_index, p.rng_stream_id, rng_flags);
        } else {
            ds_sample_fp32_kernel<<<block_dim, nullptr, p.stream>>>(
                in_ptr, t_ptr, p_ptr, u_ptr, s_ptr, pos_ptr, map_ptr, topk_ptr,
                ot_ptr, op_ptr, wv_ptr, wi_ptr,
                p.batch_size, p.vocab_size, p.top_k, p.splits, p.filtered_cap, 1u,
                p.seed_count, p.temperature_count, p.top_p_count, p.top_k_count,
                p.rng_draw_index, p.rng_stream_id, rng_flags);
        }
        ds_sample_merge_kernel<<<merge_dim, nullptr, p.stream>>>(
            wv_ptr, wi_ptr, t_ptr, p_ptr, u_ptr, s_ptr, pos_ptr, map_ptr, topk_ptr,
            ot_ptr, op_ptr, p.batch_size, p.splits, p.top_k,
            p.seed_count, p.temperature_count, p.top_p_count, p.top_k_count,
            p.rng_draw_index, p.rng_stream_id, rng_flags);
    }
}

}  // namespace ds_topk


namespace vllm_ascend {

void ds_sample_impl(
    AscendType type,
    void* stream,
    const void* logits,
    const float* temperatures,
    const float* top_p,
    const float* uniform,
    const int64_t* seeds,
    const int64_t* positions,
    const int32_t* expanded_idx_mapping,
    const int32_t* top_k_per_row,
    void* out_token_ids,
    float* out_probs,
    float* ws_values,
    int32_t* ws_indices,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t top_k,
    uint32_t splits,
    uint32_t filtered_cap,
    uint64_t seed_count,
    uint64_t temperature_count,
    uint64_t top_p_count,
    uint64_t top_k_count,
    uint32_t rng_draw_index,
    uint32_t rng_stream_id,
    bool is_drafting,
    bool use_internal_rng,
    bool index_params_by_mapping,
    bool out_int64) {
    ds_topk::SampleLaunchParams params{};
    params.logits = logits;
    params.temperatures = temperatures;
    params.top_p = top_p;
    params.uniform = uniform;
    params.seeds = seeds;
    params.positions = positions;
    params.expanded_idx_mapping = expanded_idx_mapping;
    params.top_k_per_row = top_k_per_row;
    params.out_token_ids = out_token_ids;
    params.out_probs = out_probs;
    params.ws_values = ws_values;
    params.ws_indices = ws_indices;
    params.batch_size = batch_size;
    params.vocab_size = vocab_size;
    params.top_k = top_k;
    params.splits = splits;
    params.filtered_cap = filtered_cap;
    params.seed_count = seed_count;
    params.temperature_count = temperature_count;
    params.top_p_count = top_p_count;
    params.top_k_count = top_k_count;
    params.rng_draw_index = rng_draw_index;
    params.rng_stream_id = rng_stream_id;
    params.is_drafting = is_drafting;
    params.use_internal_rng = use_internal_rng;
    params.index_params_by_mapping = index_params_by_mapping;
    params.is_bf16 = (type == AscendType::BF16);
    params.out_int64 = out_int64;
    params.stream = stream;
    ds_topk::launch_ds_sample(params);
}

}  // namespace vllm_ascend

#endif  // ASCEND_PLATFORM_310P
