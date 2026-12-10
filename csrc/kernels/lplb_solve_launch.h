/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file lplb_solve_launch.h
 * \brief Compile-time constants and launch declarations of the ``solve``
 *        direct-launch kernels, shared by the bisheng kernel translation unit
 *        and the g++ plugin translation unit.
 *
 * The CUDA reference (``lplb/resources/csrc-tmpl/minilp.cu`` L28-402) receives
 * ``GROUP_SIZE``/``DUP_PER_RANK``/``n_group``/``n_local_logical``/
 * ``n_phy_experts_per_rank`` as runtime kernel arguments of an NVRTC-compiled
 * translation unit.  This port removes NVRTC: the two structural parameters
 * that size the UB layout (``GROUP_SIZE``, ``DUP_PER_RANK``) are covered by
 * template instantiation, the remaining geometry stays a runtime argument.
 */

#ifndef LPLB_SOLVE_LAUNCH_H
#define LPLB_SOLVE_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

//: Number of logical routed experts (``N_LOGICAL`` of the reference tests); the
//: scaled workload array has exactly this many entries.
constexpr int32_t LPLB_SOLVE_N_LOGICAL = 256;
//: Upper bound of ``phy2log`` entries owned by one EP group (``group_size *
//: n_phy_experts_per_rank``).  It sizes the per-block ``phy2log`` region of the
//: unified buffer (512 int32 = 2 KB) and is enforced by the plugin before the
//: kernel is launched.  The confirmed contract needs 320 entries
//: (``torus_2d(8,4)``) and 512 for the capacity-boundary geometry.
constexpr int32_t LPLB_SOLVE_MAX_PHY_PER_BLOCK = 512;
//: Primal-dual interior point iterations (``minilp.cu`` L297-338).
constexpr int32_t LPLB_SOLVE_IPM_STEPS = 5;

extern "C" {

//! Normalise the workload: ``global_workload = local_workload / max`` (grid = 1).
void launch_lplb_solve_scale(GM_ADDR local_workload, GM_ADDR global_workload, int32_t n_experts,
                             void* stream);

//! Run the five-step IPM of one EP group per block (grid = ``n_group``).
//!
//! ``refine_from`` (1-based, in ``[1, LPLB_SOLVE_IPM_STEPS]``): the first IPM
//! step whose normal-equation solve runs the iterative refinement and whose
//! dual residual is compensated.  Steps before it use a plain fp32 vector
//! accumulation for ``r = sol @ A`` and skip the second BuildSystem /
//! GaussJordan pair (the refinement exists for output accuracy, and only the
//! last step's ``x`` is the output; early steps only search a direction).
//! ``refine_from = 1`` reproduces the original always-refined behaviour.
void launch_lplb_solve_groups(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log,
                              GM_ADDR avail_num, GM_ADDR probs, int32_t n_group,
                              int32_t group_size, int32_t dup_per_rank, int32_t n_phy,
                              int32_t n_experts_per_var, int32_t n_experts_fixed,
                              int32_t refine_from, void* stream);

//! Fused variant of the scale phase: builds the int32-truncated local workload
//! from ``w_hist[wk_src] * wk_scale`` scattered at ``wk_idx`` in-kernel, then
//! normalises it (identical arithmetic to the Python glue it replaces, see the
//! kernel comment) and pre-fills ``o_weight`` with the fallback probability.
void launch_lplb_solve_scale_fused(GM_ADDR w_hist, GM_ADDR wk_src, GM_ADDR wk_idx, GM_ADDR wk_scale,
                                   GM_ADDR global_workload, GM_ADDR o_weight, int32_t n_wk,
                                   int32_t n_ow, int32_t n_experts, int32_t n_hist, void* stream);

//! Fused variant of the groups phase: identical to
//! :cpp:func:`launch_lplb_solve_groups` plus an in-kernel scatter of the raw
//! view-space ratios to ``o_weight[ow_slot[pid * N_DUP + i]]``.  ``ow_slot``
//! must be the ``ow_idx`` table reordered from edge order into probs-slot
//! order (host-side, once per map rebuild) and the targets of different blocks
//! must be disjoint.  ``probs``/``global_workload`` are still written so the
//! fused path stays parity-testable against the plain one.
void launch_lplb_solve_groups_fused(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log,
                                    GM_ADDR avail_num, GM_ADDR probs, GM_ADDR ow_slot,
                                    GM_ADDR o_weight, int32_t n_group, int32_t group_size,
                                    int32_t dup_per_rank, int32_t n_phy, int32_t n_experts_per_var,
                                    int32_t n_experts_fixed, int32_t refine_from, void* stream);

}  // extern "C"

#endif  // LPLB_SOLVE_LAUNCH_H
