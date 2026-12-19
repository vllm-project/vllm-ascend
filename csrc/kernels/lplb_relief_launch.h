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
 * \file lplb_relief_launch.h
 * \brief Launch declaration shared by the bisheng kernel translation unit and
 *        the g++ plugin translation unit.
 *
 * The multi-replica Relief solver (arXiv 2611.11402) consumes a flat int32
 * plan built on the host by ``build_relief_plan_multi``:
 *
 *     replica_start[E+1] | replica_rank[T] | replica_slot[T]
 *     | move_a[M] | move_b[M]
 *
 * and the freshly counted per-expert histogram, and produces per-replica
 * weight slots in [0, 1] (the fraction of the expert's tokens each replica
 * should take).  ``avail`` is a one-element int32 accumulator that receives
 * an atomic +1 when the plan is invalid; the caller resets it to 0 and only
 * consumes the output when it stayed 0.
 */

#ifndef RELIEF_LAUNCH_H
#define RELIEF_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

extern "C" {

//! Multi-replica relief solve: uniform-share init + serial move-half
//! Gauss-Seidel over the pairwise move list (single AI core, scalar pipe).
//! ``slots`` is the number of allocated weight slots (0 when every expert
//! is single-instance).
void launch_lplb_relief_route_multi(GM_ADDR hist, GM_ADDR plan, GM_ADDR avail, GM_ADDR weights,
                                    int32_t ranks, int32_t experts, int32_t entries, int32_t moves,
                                    int32_t slots, int32_t passes, void* stream);

}  // extern "C"

#endif  // RELIEF_LAUNCH_H
