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
 * \file lplb_plugin.cpp
 * \brief Torch bindings for the LPLB (routing-time load balancing)
 *        direct-launch operators, compiled with the host compiler.
 *
 * The wrappers only validate shapes/dtypes/devices, allocate the outputs,
 * select the current NPU stream and launch the Ascend C kernels in
 * ``csrc/kernels/lplb_*.cpp``; no torch computation is performed on behalf of
 * the operators.
 *
 * The whole file is compiled only for SoCs whose kernels are built (see the
 * ``VLLM_ASCEND_LPLB`` definition in the top-level CMakeLists.txt); on other
 * SoCs none of the ``torch.ops._C_ascend.lplb_*`` operators exist and the
 * Python planner falls back to static replica binding.
 *
 * Value-domain invariants of the topology tables (``r2o`` in
 * ``[0, group_size)``, ``phy2log`` in ``[0, LPLB_SOLVE_N_LOGICAL)``) are
 * enforced once at view-build time by the Python adapter
 * (``vllm_ascend/distributed/eplb/lplb/npu_solve.py``), not per call: a
 * per-call check needs a device-to-host sync that costs ~380us/layer and
 * desynchronises the ranks' host timelines.
 */

#ifdef VLLM_ASCEND_LPLB

#include <cstdint>
#include <tuple>

#include <ATen/Operators.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "kernels/lplb_launch.h"
#include "kernels/lplb_relief_launch.h"
#include "kernels/lplb_route_variant.h"
#include "kernels/lplb_solve_launch.h"

namespace vllm_ascend {
namespace lplb {
namespace {

constexpr int64_t kMaxInt32 = 2147483647;

void CheckNpuInt32(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == at::kInt, name, " must be int32");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must live on NPU");
}

void CheckNpuInt32Contiguous(const torch::Tensor& tensor, const char* name)
{
    CheckNpuInt32(tensor, name);
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckNpuInt64Contiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == at::kLong, name, " must be int64");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must live on NPU");
}

//! True for the ``(GROUP_SIZE, DUP_PER_RANK)`` pairs instantiated by the solve kernel.
bool IsInstantiatedGeometry(int64_t group_size, int64_t dup_per_rank)
{
    return (group_size == 8 && dup_per_rank == 1) || (group_size == 8 && dup_per_rank == 2) ||
           (group_size == 16 && dup_per_rank == 2) || (group_size == 32 && dup_per_rank == 1) ||
           (group_size == 32 && dup_per_rank == 2);
}

// ---------------------------------------------------------------------------
// lplb_solve
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> SolveMeta(const torch::Tensor& local_workload,
                                                   const torch::Tensor& r2o,
                                                   const torch::Tensor& phy2log,
                                                   const torch::Tensor& avail_num,
                                                   int64_t refine_from)
{
    TORCH_CHECK(local_workload.dim() == 3,
                "lplb_solve: local_workload must be 3-D (n_group, group_size, n_local_logical)");
    TORCH_CHECK(r2o.dim() == 2, "lplb_solve: r2o must be 2-D (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "lplb_solve: phy2log must be 1-D");
    TORCH_CHECK(avail_num.numel() == 1, "lplb_solve: avail_num must have exactly one element");
    TORCH_CHECK(local_workload.size(1) == r2o.size(0),
                "lplb_solve: local_workload.size(1) must equal r2o.size(0)");

    auto probs = torch::empty({local_workload.size(0), r2o.size(0), r2o.size(1)},
                              local_workload.options().dtype(torch::kFloat32));
    auto global_workload =
        torch::empty(local_workload.sizes(), local_workload.options().dtype(torch::kFloat32));
    return {probs, global_workload};
}

std::tuple<torch::Tensor, torch::Tensor> SolveNpu(const torch::Tensor& local_workload,
                                                  const torch::Tensor& r2o,
                                                  const torch::Tensor& phy2log,
                                                  const torch::Tensor& avail_num,
                                                  int64_t refine_from)
{
    CheckNpuInt32Contiguous(local_workload, "lplb_solve: local_workload");
    TORCH_CHECK(local_workload.dim() == 3,
                "lplb_solve: local_workload must be 3-D (n_group, group_size, n_local_logical)");

    // r2o/phy2log may be non-contiguous views; only dtype and device are
    // mandatory here, the contiguous copies are made below.
    CheckNpuInt32(r2o, "lplb_solve: r2o");
    TORCH_CHECK(r2o.dim() == 2, "lplb_solve: r2o must be 2-D (group_size, dup_per_rank)");
    CheckNpuInt32(phy2log, "lplb_solve: phy2log");
    TORCH_CHECK(phy2log.dim() == 1, "lplb_solve: phy2log must be 1-D");
    CheckNpuInt32Contiguous(avail_num, "lplb_solve: avail_num");
    TORCH_CHECK(avail_num.numel() == 1, "lplb_solve: avail_num must have exactly one element");

    const int64_t group_size = r2o.size(0);
    const int64_t dup_per_rank = r2o.size(1);
    const int64_t n_group = local_workload.size(0);
    TORCH_CHECK(IsInstantiatedGeometry(group_size, dup_per_rank),
                "lplb_solve: r2o shape (group_size, dup_per_rank) = (", group_size, ", ",
                dup_per_rank, ") is not an instantiated geometry; supported are "
                "(8,1), (8,2), (16,2), (32,1) and (32,2)");

    TORCH_CHECK(n_group >= 1 && local_workload.size(1) == group_size,
                "lplb_solve: local_workload must be (n_group, ", group_size,
                ", n_local_logical)");
    TORCH_CHECK(local_workload.numel() == LPLB_SOLVE_N_LOGICAL,
                "lplb_solve: local_workload must have ", LPLB_SOLVE_N_LOGICAL,
                " elements (N_LOGICAL); declared capacity is ", LPLB_SOLVE_N_LOGICAL);
    const int64_t n_local_logical = local_workload.size(2);

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "lplb_solve: phy2log length ", phy2log.numel(), " is not a multiple of n_group * "
                "group_size = ", ep_size);
    const int64_t n_phy = phy2log.numel() / ep_size;
    TORCH_CHECK(n_phy >= n_local_logical,
                "lplb_solve: phy2log implies n_phy = ", n_phy, " < n_local_logical = ",
                n_local_logical);
    TORCH_CHECK((n_phy - n_local_logical) % dup_per_rank == 0,
                "lplb_solve: phy2log implies (n_phy - n_local_logical) = ",
                (n_phy - n_local_logical), " is not a multiple of dup_per_rank = ",
                dup_per_rank);
    const int64_t n_experts_per_var = (n_phy - n_local_logical) / dup_per_rank;
    const int64_t n_experts_fixed = n_local_logical - dup_per_rank * n_experts_per_var;
    TORCH_CHECK(n_experts_per_var >= 1 && n_experts_fixed >= 0,
                "lplb_solve: phy2log implies n_experts_per_var = ", n_experts_per_var,
                " and n_experts_fixed = ", n_experts_fixed,
                "; both must be non-negative and n_experts_per_var >= 1");
    TORCH_CHECK(group_size * n_phy <= LPLB_SOLVE_MAX_PHY_PER_BLOCK,
                "lplb_solve: phy2log implies ", group_size * n_phy,
                " entries per EP group, above the declared kernel capacity of ",
                LPLB_SOLVE_MAX_PHY_PER_BLOCK);

    TORCH_CHECK(refine_from >= 1 && refine_from <= LPLB_SOLVE_IPM_STEPS,
                "lplb_solve: refine_from must be in [1, ", LPLB_SOLVE_IPM_STEPS, "], got ",
                refine_from);

    const c10::OptionalDeviceGuard guard(local_workload.device());
    auto outputs = SolveMeta(local_workload, r2o, phy2log, avail_num, refine_from);
    auto& probs = std::get<0>(outputs);
    auto& global_workload = std::get<1>(outputs);

    const torch::Tensor r2o_contiguous = r2o.contiguous();
    const torch::Tensor phy2log_contiguous = phy2log.contiguous();

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto workload_ptr = static_cast<GM_ADDR>(local_workload.data_ptr());
    const auto global_workload_ptr = static_cast<GM_ADDR>(global_workload.data_ptr());
    const auto r2o_ptr = static_cast<GM_ADDR>(r2o_contiguous.data_ptr());
    const auto phy2log_ptr = static_cast<GM_ADDR>(phy2log_contiguous.data_ptr());
    const auto avail_ptr = static_cast<GM_ADDR>(avail_num.data_ptr());
    const auto probs_ptr = static_cast<GM_ADDR>(probs.data_ptr());
    const int32_t n_group32 = static_cast<int32_t>(n_group);
    const int32_t group_size32 = static_cast<int32_t>(group_size);
    const int32_t dup32 = static_cast<int32_t>(dup_per_rank);
    const int32_t n_phy32 = static_cast<int32_t>(n_phy);
    const int32_t per_var32 = static_cast<int32_t>(n_experts_per_var);
    const int32_t fixed32 = static_cast<int32_t>(n_experts_fixed);
    const int32_t refine32 = static_cast<int32_t>(refine_from);

    auto acl_call = [=]() -> int {
        // Phase 1 (grid = 1) and phase 2 (grid = n_group) are stream ordered;
        // the launch boundary replaces the cooperative grid barrier.
        launch_lplb_solve_scale(workload_ptr, global_workload_ptr, LPLB_SOLVE_N_LOGICAL, stream);
        launch_lplb_solve_groups(global_workload_ptr, r2o_ptr, phy2log_ptr, avail_ptr, probs_ptr,
                                 n_group32, group_size32, dup32, n_phy32, per_var32, fixed32,
                                 refine32, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbSolve", acl_call);
    return {probs, global_workload};
}

// ---------------------------------------------------------------------------
// lplb_solve_fused
// ---------------------------------------------------------------------------
//! Fused single-op variant of the planner's per-call glue: the scale phase
//! builds ``wk`` from ``w_hist[wk_src] * wk_scale`` scattered at ``wk_idx``
//! in-kernel, and the groups phase additionally scatters the raw view-space
//! ratios into ``o_weight[ow_slot[...]]``.  This replaces the seven small
//! torch ops around the two launches with one op.
//!
//! Contracts (beyond the shape checks below), enforced host-side by the
//! Python adapter at view-build time, same as ``lplb_solve``'s value domains:
//!   * ``wk_idx`` in ``[0, n_local_logical)``, ``wk_src`` in
//!     ``[0, LPLB_SOLVE_N_LOGICAL)`` and pairwise-disjoint ``wk_idx`` entries;
//!   * ``ow_slot`` is ``ow_idx`` reordered from edge order into probs-slot
//!     order — a permutation of ``[0, group_size * dup_per_rank)``;
//!   * ``o_weight`` is overwritten: fallback fill + raw ratios (the caller
//!     must not read it across a failed call).
//! ``probs``/``global_workload`` are still produced so the fused path is
//! parity-testable against ``lplb_solve`` bit for bit.
std::tuple<torch::Tensor, torch::Tensor> SolveFusedMeta(const torch::Tensor& w_hist,
                                                        const torch::Tensor& wk_src,
                                                        const torch::Tensor& wk_idx,
                                                        const torch::Tensor& wk_scale,
                                                        const torch::Tensor& r2o,
                                                        const torch::Tensor& phy2log,
                                                        const torch::Tensor& avail_num,
                                                        const torch::Tensor& ow_slot,
                                                        const torch::Tensor& o_weight,
                                                        int64_t n_local_logical,
                                                        int64_t refine_from)
{
    TORCH_CHECK(w_hist.dim() == 1, "lplb_solve_fused: w_hist must be 1-D");
    TORCH_CHECK(r2o.dim() == 2, "lplb_solve_fused: r2o must be 2-D (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "lplb_solve_fused: phy2log must be 1-D");
    TORCH_CHECK(avail_num.numel() == 1, "lplb_solve_fused: avail_num must have exactly one element");
    TORCH_CHECK(wk_src.sizes() == wk_idx.sizes() && wk_src.sizes() == wk_scale.sizes(),
                "lplb_solve_fused: wk_src/wk_idx/wk_scale must have identical shapes");
    TORCH_CHECK(ow_slot.sizes() == o_weight.sizes(),
                "lplb_solve_fused: ow_slot and o_weight must have identical shapes");
    const auto probs = torch::empty({1, r2o.size(0), r2o.size(1)},
                                    r2o.options().dtype(torch::kFloat32));
    const auto global_workload = torch::empty(
        {1, r2o.size(0), n_local_logical}, r2o.options().dtype(torch::kFloat32));
    return {probs, global_workload};
}

std::tuple<torch::Tensor, torch::Tensor> SolveFusedNpu(const torch::Tensor& w_hist,
                                                       const torch::Tensor& wk_src,
                                                       const torch::Tensor& wk_idx,
                                                       const torch::Tensor& wk_scale,
                                                       const torch::Tensor& r2o,
                                                       const torch::Tensor& phy2log,
                                                       const torch::Tensor& avail_num,
                                                       const torch::Tensor& ow_slot,
                                                       const torch::Tensor& o_weight,
                                                       int64_t n_local_logical,
                                                       int64_t refine_from)
{
    CheckNpuInt32Contiguous(w_hist, "lplb_solve_fused: w_hist");
    TORCH_CHECK(w_hist.dim() == 1, "lplb_solve_fused: w_hist must be 1-D");
    TORCH_CHECK(w_hist.numel() > 0 && w_hist.numel() <= LPLB_SOLVE_N_LOGICAL,
                "lplb_solve_fused: unsupported histogram length ", w_hist.numel());
    CheckNpuInt32Contiguous(wk_src, "lplb_solve_fused: wk_src");
    CheckNpuInt32Contiguous(wk_idx, "lplb_solve_fused: wk_idx");
    TORCH_CHECK(wk_src.numel() == wk_idx.numel(),
                "lplb_solve_fused: wk_src/wk_idx must have identical lengths");
    TORCH_CHECK(wk_src.numel() >= 1 && wk_src.numel() <= LPLB_SOLVE_N_LOGICAL,
                "lplb_solve_fused: wk tables must have between 1 and ", LPLB_SOLVE_N_LOGICAL,
                " entries, got ", wk_src.numel());
    TORCH_CHECK(wk_scale.scalar_type() == at::kFloat, "lplb_solve_fused: wk_scale must be float32");
    TORCH_CHECK(wk_scale.device().type() == c10::DeviceType::PrivateUse1,
                "lplb_solve_fused: wk_scale must live on NPU");
    TORCH_CHECK(wk_scale.is_contiguous(), "lplb_solve_fused: wk_scale must be contiguous");
    TORCH_CHECK(wk_scale.numel() == wk_src.numel(),
                "lplb_solve_fused: wk_scale must match wk_src/wk_idx in length");

    CheckNpuInt32(r2o, "lplb_solve_fused: r2o");
    TORCH_CHECK(r2o.dim() == 2, "lplb_solve_fused: r2o must be 2-D (group_size, dup_per_rank)");
    CheckNpuInt32(phy2log, "lplb_solve_fused: phy2log");
    TORCH_CHECK(phy2log.dim() == 1, "lplb_solve_fused: phy2log must be 1-D");
    CheckNpuInt32Contiguous(avail_num, "lplb_solve_fused: avail_num");
    TORCH_CHECK(avail_num.numel() == 1, "lplb_solve_fused: avail_num must have exactly one element");
    CheckNpuInt32Contiguous(ow_slot, "lplb_solve_fused: ow_slot");
    TORCH_CHECK(o_weight.scalar_type() == at::kFloat, "lplb_solve_fused: o_weight must be float32");
    TORCH_CHECK(o_weight.device().type() == c10::DeviceType::PrivateUse1,
                "lplb_solve_fused: o_weight must live on NPU");
    TORCH_CHECK(o_weight.is_contiguous(), "lplb_solve_fused: o_weight must be contiguous");

    const int64_t group_size = r2o.size(0);
    const int64_t dup_per_rank = r2o.size(1);
    // The fused scatter contract is per-group disjoint slots; the adapter (and
    // the deployment geometry) always builds a single virtual EP group.
    const int64_t n_group = 1;
    TORCH_CHECK(n_local_logical * group_size == LPLB_SOLVE_N_LOGICAL,
                "lplb_solve_fused: n_local_logical = ", n_local_logical, " must satisfy "
                "n_local_logical * group_size = ", LPLB_SOLVE_N_LOGICAL);
    TORCH_CHECK(IsInstantiatedGeometry(group_size, dup_per_rank),
                "lplb_solve_fused: r2o shape (", group_size, ", ", dup_per_rank,
                ") is not an instantiated geometry");
    TORCH_CHECK(ow_slot.numel() == n_group * group_size * dup_per_rank,
                "lplb_solve_fused: ow_slot must have n_group * group_size * dup_per_rank = ",
                n_group * group_size * dup_per_rank, " entries, got ", ow_slot.numel());
    TORCH_CHECK(o_weight.numel() == ow_slot.numel(),
                "lplb_solve_fused: o_weight must match ow_slot in length");

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "lplb_solve_fused: phy2log length is not a multiple of ", ep_size);
    const int64_t n_phy = phy2log.numel() / ep_size;
    TORCH_CHECK(n_phy >= n_local_logical,
                "lplb_solve_fused: phy2log implies n_phy = ", n_phy, " < n_local_logical = ",
                n_local_logical);
    TORCH_CHECK((n_phy - n_local_logical) % dup_per_rank == 0,
                "lplb_solve_fused: (n_phy - n_local_logical) is not a multiple of dup_per_rank");
    const int64_t n_experts_per_var = (n_phy - n_local_logical) / dup_per_rank;
    const int64_t n_experts_fixed = n_local_logical - dup_per_rank * n_experts_per_var;
    TORCH_CHECK(n_experts_per_var >= 1 && n_experts_fixed >= 0,
                "lplb_solve_fused: derived n_experts_per_var = ", n_experts_per_var,
                " and n_experts_fixed = ", n_experts_fixed, " out of range");
    TORCH_CHECK(group_size * n_phy <= LPLB_SOLVE_MAX_PHY_PER_BLOCK,
                "lplb_solve_fused: phy2log implies ", group_size * n_phy,
                " entries per EP group, above the declared kernel capacity of ",
                LPLB_SOLVE_MAX_PHY_PER_BLOCK);
    TORCH_CHECK(refine_from >= 1 && refine_from <= LPLB_SOLVE_IPM_STEPS,
                "lplb_solve_fused: refine_from must be in [1, ", LPLB_SOLVE_IPM_STEPS, "], got ",
                refine_from);

    const c10::OptionalDeviceGuard guard(w_hist.device());
    auto outputs = SolveFusedMeta(w_hist, wk_src, wk_idx, wk_scale, r2o, phy2log, avail_num,
                                  ow_slot, o_weight, n_local_logical, refine_from);
    auto& probs = std::get<0>(outputs);
    auto& global_workload = std::get<1>(outputs);

    const torch::Tensor r2o_contiguous = r2o.contiguous();
    const torch::Tensor phy2log_contiguous = phy2log.contiguous();

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto w_hist_ptr = static_cast<GM_ADDR>(w_hist.data_ptr());
    const auto wk_src_ptr = static_cast<GM_ADDR>(wk_src.data_ptr());
    const auto wk_idx_ptr = static_cast<GM_ADDR>(wk_idx.data_ptr());
    const auto wk_scale_ptr = static_cast<GM_ADDR>(wk_scale.data_ptr());
    const auto global_workload_ptr = static_cast<GM_ADDR>(global_workload.data_ptr());
    const auto o_weight_ptr = static_cast<GM_ADDR>(o_weight.data_ptr());
    const auto r2o_ptr = static_cast<GM_ADDR>(r2o_contiguous.data_ptr());
    const auto phy2log_ptr = static_cast<GM_ADDR>(phy2log_contiguous.data_ptr());
    const auto avail_ptr = static_cast<GM_ADDR>(avail_num.data_ptr());
    const auto probs_ptr = static_cast<GM_ADDR>(probs.data_ptr());
    const auto ow_slot_ptr = static_cast<GM_ADDR>(ow_slot.data_ptr());
    const int32_t n_wk32 = static_cast<int32_t>(wk_src.numel());
    const int32_t n_ow32 = static_cast<int32_t>(ow_slot.numel());
    const int32_t group_size32 = static_cast<int32_t>(group_size);
    const int32_t dup32 = static_cast<int32_t>(dup_per_rank);
    const int32_t n_phy32 = static_cast<int32_t>(n_phy);
    const int32_t per_var32 = static_cast<int32_t>(n_experts_per_var);
    const int32_t fixed32 = static_cast<int32_t>(n_experts_fixed);
    const int32_t refine32 = static_cast<int32_t>(refine_from);

    auto acl_call = [=]() -> int {
        // Phase 1 builds ``wk`` and fills ``o_weight`` with the fallback,
        // phase 2 scatters the ratios into it; same launch boundary as
        // ``lplb_solve``.
        launch_lplb_solve_scale_fused(w_hist_ptr, wk_src_ptr, wk_idx_ptr, wk_scale_ptr,
                                      global_workload_ptr, o_weight_ptr, n_wk32, n_ow32,
                                      LPLB_SOLVE_N_LOGICAL, static_cast<int32_t>(w_hist.numel()),
                                      stream);
        launch_lplb_solve_groups_fused(global_workload_ptr, r2o_ptr, phy2log_ptr, avail_ptr,
                                       probs_ptr, ow_slot_ptr, o_weight_ptr, n_group,
                                       group_size32, dup32, n_phy32, per_var32, fixed32, refine32,
                                       stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbSolveFused", acl_call);
    return {probs, global_workload};
}

// ---------------------------------------------------------------------------
// lplb_count_idx
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> CountIdxMeta(const torch::Tensor& idx, int64_t n_sms,
                                                      int64_t block_dim)
{
    TORCH_CHECK(n_sms > 0, "lplb_count_idx: n_sms must be positive");
    TORCH_CHECK(block_dim > 0, "lplb_count_idx: block_dim must be positive");
    auto total = torch::empty({LPLB_N_LOGICAL}, idx.options().dtype(torch::kInt32));
    auto matrix = torch::empty({n_sms, LPLB_N_LOGICAL}, idx.options().dtype(torch::kInt32));
    return {total, matrix};
}

std::tuple<torch::Tensor, torch::Tensor> CountIdxNpu(const torch::Tensor& idx, int64_t n_sms,
                                                     int64_t block_dim)
{
    CheckNpuInt64Contiguous(idx, "lplb_count_idx: idx");
    TORCH_CHECK(n_sms <= kMaxInt32 && block_dim <= kMaxInt32,
                "lplb_count_idx: scalar out of int32 range");
    TORCH_CHECK(idx.numel() <= kMaxInt32, "lplb_count_idx: idx is too large");
    const c10::OptionalDeviceGuard guard(idx.device());

    auto outputs = CountIdxMeta(idx, n_sms, block_dim);
    auto& total = std::get<0>(outputs);
    auto& matrix = std::get<1>(outputs);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto idx_ptr = static_cast<GM_ADDR>(idx.data_ptr());
    const auto matrix_ptr = static_cast<GM_ADDR>(matrix.data_ptr());
    const auto total_ptr = static_cast<GM_ADDR>(total.data_ptr());
    const int32_t n_elements = static_cast<int32_t>(idx.numel());
    const int32_t n_sms32 = static_cast<int32_t>(n_sms);
    const int32_t align = static_cast<int32_t>(block_dim);

    auto acl_call = [=]() -> int {
        launch_lplb_count_idx(idx_ptr, matrix_ptr, total_ptr, n_elements, n_sms32, align, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbCountIdx", acl_call);
    return {total, matrix};
}

// ---------------------------------------------------------------------------
// lplb_map_idx / lplb_map_idx_translated
// ---------------------------------------------------------------------------
torch::Tensor MapIdxMeta(const torch::Tensor& mapping_idx, const torch::Tensor&,
                         const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                         int64_t, int64_t)
{
    return torch::empty_like(mapping_idx);
}

torch::Tensor MapIdxImpl(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                         const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                         const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim,
                         const torch::Tensor& translate)
{
    CheckNpuInt64Contiguous(mapping_idx, "lplb_map_idx: mapping_idx");
    TORCH_CHECK(o_weight.scalar_type() == at::kFloat, "lplb_map_idx: o_weight must be float32");
    TORCH_CHECK(o_weight.is_contiguous(), "lplb_map_idx: o_weight must be contiguous");
    TORCH_CHECK(o_weight.device().type() == c10::DeviceType::PrivateUse1,
                "lplb_map_idx: o_weight must live on NPU");
    CheckNpuInt32Contiguous(local_workload_by_sm, "lplb_map_idx: local_workload_by_sm");
    CheckNpuInt32Contiguous(o2r, "lplb_map_idx: o2r");
    CheckNpuInt32Contiguous(phy2log, "lplb_map_idx: phy2log");

    TORCH_CHECK(o_weight.dim() == 3,
                "lplb_map_idx: o_weight must be (n_group, group_size, dup_per_rank)");
    TORCH_CHECK(o2r.dim() == 2, "lplb_map_idx: o2r must be (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "lplb_map_idx: phy2log must be 1-D");
    TORCH_CHECK(local_workload_by_sm.dim() == 2, "lplb_map_idx: local_workload_by_sm must be 2-D");
    TORCH_CHECK(n_sms > 0 && block_dim > 0, "lplb_map_idx: n_sms and block_dim must be positive");
    TORCH_CHECK(n_sms <= kMaxInt32 && block_dim <= kMaxInt32,
                "lplb_map_idx: scalar out of int32 range");
    TORCH_CHECK(mapping_idx.numel() <= kMaxInt32, "lplb_map_idx: mapping_idx is too large");

    const int64_t n_group = o_weight.size(0);
    const int64_t group_size = o_weight.size(1);
    const int64_t dup_per_rank = o_weight.size(2);
    TORCH_CHECK(group_size == LPLB_GROUP_SIZE && dup_per_rank == LPLB_DUP_PER_RANK,
                "lplb_map_idx: only GROUP_SIZE=", LPLB_GROUP_SIZE,
                " and DUP_PER_RANK=", LPLB_DUP_PER_RANK, " are instantiated");
    TORCH_CHECK(o2r.size(0) == group_size && o2r.size(1) == dup_per_rank,
                "lplb_map_idx: o2r shape mismatch");

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(ep_size > 0 && LPLB_N_LOGICAL % ep_size == 0,
                "lplb_map_idx: inconsistent topology");
    const int64_t n_local_logical = LPLB_N_LOGICAL / ep_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "lplb_map_idx: phy2log length is not a multiple of ep_size");
    const int64_t n_local_experts = phy2log.numel() / ep_size;
    const int64_t extra_local = n_local_experts - n_local_logical;
    TORCH_CHECK(extra_local >= 0 && extra_local % LPLB_DUP_PER_RANK == 0,
                "lplb_map_idx: inconsistent redundant expert count");
    const int64_t n_combined = extra_local / LPLB_DUP_PER_RANK;

    TORCH_CHECK(local_workload_by_sm.size(0) == n_sms &&
                    local_workload_by_sm.size(1) == LPLB_N_LOGICAL,
                "lplb_map_idx: local_workload_by_sm must be (n_sms, ", LPLB_N_LOGICAL, ")");

    const c10::OptionalDeviceGuard guard(mapping_idx.device());
    const bool translated = translate.defined();
    if (translated) {
        CheckNpuInt64Contiguous(translate, "lplb_map_idx_translated: translate");
        TORCH_CHECK(translate.device() == mapping_idx.device() && translate.dim() == 1 &&
                    translate.numel() == phy2log.numel(),
                    "lplb_map_idx_translated: table mismatch");
    }
    auto mapped = translated
                      ? torch::empty_like(mapping_idx, mapping_idx.options().dtype(torch::kInt32))
                      : torch::empty_like(mapping_idx);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto idx_ptr = static_cast<GM_ADDR>(mapping_idx.data_ptr());
    const auto weight_ptr = static_cast<GM_ADDR>(o_weight.data_ptr());
    const auto workload_ptr = static_cast<GM_ADDR>(local_workload_by_sm.data_ptr());
    const auto o2r_ptr = static_cast<GM_ADDR>(o2r.data_ptr());
    const auto phy2log_ptr = static_cast<GM_ADDR>(phy2log.data_ptr());
    const auto out_ptr = static_cast<GM_ADDR>(mapped.data_ptr());
    const int32_t n_elements = static_cast<int32_t>(mapping_idx.numel());
    const int32_t n_sms32 = static_cast<int32_t>(n_sms);
    const int32_t align = static_cast<int32_t>(block_dim);
    const int32_t n_group32 = static_cast<int32_t>(n_group);
    const int32_t n_local_experts32 = static_cast<int32_t>(n_local_experts);
    const int32_t n_combined32 = static_cast<int32_t>(n_combined);

    auto acl_call = [=]() -> int {
        if (translated) {
            launch_lplb_map_translated(idx_ptr, weight_ptr, workload_ptr, o2r_ptr, phy2log_ptr,
                                       out_ptr, static_cast<GM_ADDR>(translate.data_ptr()),
                                       n_elements, n_sms32, align, n_group32, n_local_experts32,
                                       n_combined32, stream);
        } else {
            launch_lplb_map_idx(idx_ptr, weight_ptr, workload_ptr, o2r_ptr, phy2log_ptr, out_ptr,
                                n_elements, n_sms32, align, n_group32, n_local_experts32,
                                n_combined32, stream);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbMapIdx", acl_call);
    return mapped;
}

torch::Tensor MapIdxNpu(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                        const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                        const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim)
{
    return MapIdxImpl(mapping_idx, o_weight, local_workload_by_sm, o2r, phy2log, n_sms, block_dim,
                      {});
}

torch::Tensor MapTranslatedNpu(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                               const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                               const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim,
                               const torch::Tensor& translate)
{
    return MapIdxImpl(mapping_idx, o_weight, local_workload_by_sm, o2r, phy2log, n_sms, block_dim,
                      translate);
}

torch::Tensor MapTranslatedMeta(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                                const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                                const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim,
                                const torch::Tensor& translate)
{
    return torch::empty_like(mapping_idx, mapping_idx.options().dtype(torch::kInt32));
}

// ---------------------------------------------------------------------------
// Unified route: lplb_route / lplb_route_prepare / lplb_route_finish
// / lplb_route_ordered_map (extern "C" launchers of the route kernels)
// ---------------------------------------------------------------------------
extern "C" void real_count(GM_ADDR, GM_ADDR, int, int, int, void*);
extern "C" void real_prefix(GM_ADDR, GM_ADDR, int, void*);
extern "C" void real_map(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int, int, int, void*);
extern "C" void route_scale(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int, int, int,
                            bool, void*);
extern "C" void route_groups(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int,
                             int, GM_ADDR, void*);
#if LPLB_INLINE_WORKLOAD
extern "C" void route_groups_from_hist(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                       GM_ADDR, int, int, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int,
                                       int, void*);
#endif

using T = at::Tensor;
using Pair = std::tuple<T, T>;
GM_ADDR ptr(const T& t) { return static_cast<GM_ADDR>(t.data_ptr()); }

void checkIds(const T& ids)
{
    TORCH_CHECK(ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                    ids.device().type() == c10::DeviceType::PrivateUse1 && ids.numel() > 0 &&
                    ids.numel() <= INT32_MAX / 499,
                "lplb_route: expected contiguous NPU int32 IDs within count range");
}

void checkTensor(const T& t, const T& ids, at::ScalarType dt, int64_t n)
{
    TORCH_CHECK(t.device() == ids.device() && t.scalar_type() == dt && t.is_contiguous() &&
                    t.numel() == n,
                "lplb_route: invalid input tensor");
}

Pair prepare(const T& ids, int64_t experts)
{
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    TORCH_CHECK(experts > 0 && experts <= 512 && experts % 8 == 0,
                "lplb_route: invalid histogram width");
    auto matrix = at::empty({24, experts}, ids.options());
    auto hist = at::empty({experts}, ids.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbRoutePrepare", [=]() -> int {
        real_count(ptr(ids), ptr(matrix), ids.numel(), experts, 0, stream);
        real_prefix(ptr(matrix), ptr(hist), experts, stream);
        return 0;
    });
    return {hist, matrix};
}

Pair routeImpl(const T& ids, const T& matrix, const T& hist, const T& table, const T& src,
               const T& idx, const T& scale, const T& r2o, const T& phy, const T& slots,
               const T& avail, int64_t refine, bool full, const c10::optional<T>& plan)
{
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    TORCH_CHECK(r2o.dim() == 2 && (r2o.size(0) == 8 || r2o.size(0) == 16) && r2o.size(1) == 2,
                "lplb_route: unsupported native geometry");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == 3 && table.size(1) > 0 &&
                    table.size(1) <= 512 && table.size(1) % 8 == 0,
                "lplb_route: invalid tables");
    const int ep = r2o.size(0), experts = table.size(1);
    if (plan.has_value()) {
        const int64_t edges = r2o.numel();
        const int64_t stride = ((2 * edges + ep + 2 + 7) / 8) * 8;
        const int64_t words = ((edges + 7) / 8) * 8 + (ep + edges) * stride;
        checkTensor(*plan, ids, at::kInt, words);
    }
    const int n = ids.numel(), nw = src.numel();
    TORCH_CHECK(nw >= 1 && nw <= 32 * ep && refine >= 1 && refine <= 5,
                "lplb_route: invalid solve geometry");
    checkTensor(table, ids, at::kInt, 3 * experts);
    checkTensor(src, ids, at::kInt, nw);
    checkTensor(idx, ids, at::kInt, nw);
    checkTensor(scale, ids, at::kFloat, nw);
    checkTensor(r2o, ids, at::kInt, ep * 2);
    checkTensor(slots, ids, at::kInt, ep * 2);
    checkTensor(phy, ids, at::kInt, 34 * ep);
    checkTensor(avail, ids, at::kInt, 1);
    checkTensor(matrix, ids, at::kInt, 24 * experts);
    if (!full) checkTensor(hist, ids, at::kInt, experts);
    auto result = at::empty_like(ids);
    auto fp = ids.options().dtype(at::kFloat);
    auto global = (!full && LPLB_INLINE_WORKLOAD) ? T{} : at::empty({32 * ep}, fp);
    auto probs = at::empty({2 * ep}, fp), ow = at::empty({2 * ep}, fp);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbRoute64", [=]() -> int {
        if (full) real_count(ptr(ids), ptr(matrix), n, experts, 0, stream);
#if LPLB_INLINE_WORKLOAD
        if (!full) {
            route_groups_from_hist(ptr(hist), ptr(r2o), ptr(phy), ptr(avail), ptr(probs),
                                   ptr(slots), ptr(ow), ep, refine,
                                   plan.has_value() ? ptr(*plan) : nullptr, ptr(src), ptr(idx),
                                   ptr(scale), nw, experts, stream);
        } else
#endif
        {
            route_scale(full ? ptr(matrix) : ptr(hist), ptr(src), ptr(idx), ptr(scale), ptr(global),
                        ptr(ow), nw, ep, experts, full, stream);
            route_groups(ptr(global), ptr(r2o), ptr(phy), ptr(avail), ptr(probs), ptr(slots),
                         ptr(ow), ep, refine, plan.has_value() ? ptr(*plan) : nullptr, stream);
        }
        real_map(ptr(ids), ptr(matrix), ptr(table), ptr(ow), ptr(result), n, experts, 2 * ep,
                 stream);
        return 0;
    });
    return {result, ow};
}

Pair route(const T& ids, const T& table, const T& src, const T& idx, const T& scale, const T& r2o,
           const T& phy, const T& slots, const T& avail, int64_t refine, const c10::optional<T>& plan)
{
    return routeImpl(ids, at::empty({24, table.size(1)}, ids.options()), {}, table, src, idx,
                     scale, r2o, phy, slots, avail, refine, true, plan);
}

Pair finish(const T& ids, const T& matrix, const T& hist, const T& table, const T& src,
            const T& idx, const T& scale, const T& r2o, const T& phy, const T& slots,
            const T& avail, int64_t refine, const c10::optional<T>& plan)
{
    return routeImpl(ids, matrix, hist, table, src, idx, scale, r2o, phy, slots, avail, refine,
                     false, plan);
}

extern "C" void ordered_map(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int, int, void*);
extern "C" void real_map_multi(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int, int, int, void*);

T ordered(const T& ids, const T& prefix, const T& table, const T& limits)
{
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    int experts = limits.numel();
    TORCH_CHECK(experts > 0 && experts <= 512 && experts % 8 == 0,
                "lplb_route_ordered_map: invalid width");
    checkTensor(prefix, ids, at::kInt, 24 * experts);
    checkTensor(table, ids, at::kInt, 3 * experts);
    checkTensor(limits, ids, at::kInt, experts);
    auto out = at::empty_like(ids);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbOrderedMap", [=]() -> int {
        ordered_map(ptr(ids), ptr(prefix), ptr(table), ptr(limits), ptr(out), ids.numel(), experts,
                    stream);
        return 0;
    });
    return out;
}

// ---------------------------------------------------------------------------
// lplb_relief_finish_multi
// ---------------------------------------------------------------------------
// Fused hot-path op of the relief arm: solves the multi-replica split
// weights from the freshly counted histogram, then maps the routed ids
// through the multi-replica weighted map kernel -- one op call per layer
// per step.
//
// Plan contract (see csrc/kernels/lplb_relief_launch.h): plan =
// replica_start[E+1] | replica_rank[T] | replica_slot[T] | move_a[M] |
// move_b[M]; table = [8, E] rows phy_0..phy_3 | wslot_0..wslot_2 | K (-1
// padding).  K_e in [1, 4] is a kernel hard cap; the planner degrades
// larger groups to static binding before building the plan.  ``avail`` is
// a one-element int32 accumulator the solve kernel bumps atomically on an
// invalid plan; the caller owns resetting it.
constexpr int64_t kMaxPasses = 64;

std::tuple<torch::Tensor, torch::Tensor> ReliefFinishMultiNpu(
    const torch::Tensor& ids, const torch::Tensor& prefix, const torch::Tensor& hist,
    const torch::Tensor& table, const torch::Tensor& plan, const torch::Tensor& avail,
    int64_t ep_size, int64_t n_weights, int64_t entries, int64_t moves, int64_t passes)
{
    CheckNpuInt32Contiguous(hist, "lplb_relief_finish_multi: hist");
    CheckNpuInt32Contiguous(plan, "lplb_relief_finish_multi: plan");
    CheckNpuInt32Contiguous(avail, "lplb_relief_finish_multi: avail");
    CheckNpuInt32Contiguous(ids, "lplb_relief_finish_multi: ids");
    CheckNpuInt32Contiguous(prefix, "lplb_relief_finish_multi: prefix");
    CheckNpuInt32Contiguous(table, "lplb_relief_finish_multi: table");
    TORCH_CHECK(hist.dim() == 1 && plan.dim() == 1 && avail.numel() == 1,
                "lplb_relief_finish_multi: hist/plan must be 1-D and avail one element");
    const int64_t e = hist.numel();
    TORCH_CHECK(e > 0 && e <= kMaxInt32 && entries >= e && entries <= 4 * e && moves >= 0 &&
                    moves <= 4 * entries && plan.numel() == e + 1 + 2 * entries + 2 * moves &&
                    ep_size >= 1 && n_weights >= 0 && passes >= 1 && passes <= kMaxPasses,
                "lplb_relief_finish_multi: invalid relief plan geometry");
    // Multi-replica map geometry: the 24-row prefix matrix from
    // lplb_route_prepare, the [8, E] placement table, and the map kernel's
    // hard-wired E <= 512 (E % 8 == 0 by the n_logical geometry).
    TORCH_CHECK(e <= 512 && e % 8 == 0 && table.dim() == 2 && table.size(0) == 8 &&
                    table.size(1) == e && prefix.numel() == 24 * e && ids.numel() > 0 &&
                    ids.numel() <= kMaxInt32 / 499,
                "lplb_relief_finish_multi: invalid multi-replica map arguments");
    // The solve kernel keeps its whole state in the UB of one AI core.
    TORCH_CHECK(4 * (e + 1 + 2 * entries + 2 * moves) + 4 * e + 8 * ep_size +
                    8 * (entries + 1) + 4 * entries + 4 * (n_weights + 1) + 32 + 224 <= 160 * 1024,
                "lplb_relief_finish_multi: plan exceeds the device UB capacity");

    const c10::OptionalDeviceGuard guard(hist.device());
    auto weights = torch::empty({n_weights}, hist.options().dtype(torch::kFloat));
    auto out = torch::empty_like(ids);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto ids_ptr = static_cast<GM_ADDR>(ids.data_ptr());
    const auto prefix_ptr = static_cast<GM_ADDR>(prefix.data_ptr());
    const auto hist_ptr = static_cast<GM_ADDR>(hist.data_ptr());
    const auto table_ptr = static_cast<GM_ADDR>(table.data_ptr());
    const auto plan_ptr = static_cast<GM_ADDR>(plan.data_ptr());
    const auto avail_ptr = static_cast<GM_ADDR>(avail.data_ptr());
    const auto weights_ptr = static_cast<GM_ADDR>(weights.data_ptr());
    const auto out_ptr = static_cast<GM_ADDR>(out.data_ptr());
    const auto n32 = static_cast<int32_t>(ids.numel());
    const auto e32 = static_cast<int32_t>(e);
    const auto nw32 = static_cast<int32_t>(n_weights);

    auto acl_call = [=]() -> int {
        launch_lplb_relief_route_multi(hist_ptr, plan_ptr, avail_ptr, weights_ptr,
                                       static_cast<int32_t>(ep_size), e32,
                                       static_cast<int32_t>(entries), static_cast<int32_t>(moves),
                                       nw32, static_cast<int32_t>(passes), stream);
        real_map_multi(ids_ptr, prefix_ptr, table_ptr, weights_ptr, out_ptr, n32, e32, nw32,
                       stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbReliefFinishMulti", acl_call);
    return {out, weights};
}

}  // namespace

}  // namespace lplb
}  // namespace vllm_ascend

// ---------------------------------------------------------------------------
// Operator registration (schemas + Meta + PrivateUse1 backends) in the
// ``_C_ascend`` torch library namespace, same as the other direct-launch ops.
// ---------------------------------------------------------------------------
TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("lplb_solve(Tensor local_workload, Tensor r2o, Tensor phy2log, Tensor avail_num, "
          "int refine_from=1) -> (Tensor, Tensor)");
    m.def("lplb_solve_fused(Tensor w_hist, Tensor wk_src, Tensor wk_idx, Tensor wk_scale, "
          "Tensor r2o, Tensor phy2log, Tensor avail_num, Tensor ow_slot, Tensor o_weight, "
          "int n_local_logical, int refine_from=1) -> (Tensor, Tensor)");
    m.def("lplb_count_idx(Tensor idx, int n_sms, int block_dim=256) -> (Tensor, Tensor)");
    m.def("lplb_map_idx(Tensor mapping_idx, Tensor o_weight, Tensor local_workload_by_sm, "
          "Tensor o2r, Tensor phy2log, int n_sms, int block_dim=256) -> Tensor");
    m.def("lplb_map_idx_translated(Tensor mapping_idx, Tensor o_weight, "
          "Tensor local_workload_by_sm, Tensor o2r, Tensor phy2log, int n_sms, int block_dim, "
          "Tensor translate) -> Tensor");
    m.def("lplb_route(Tensor ids, Tensor table, Tensor src, Tensor idx, Tensor scale, Tensor r2o, "
          "Tensor phy, Tensor slots, Tensor(a!) avail, int refine, Tensor? plan=None) "
          "-> (Tensor, Tensor)");
    m.def("lplb_route_prepare(Tensor ids, int experts) -> (Tensor, Tensor)");
    m.def("lplb_route_finish(Tensor ids, Tensor matrix, Tensor hist, Tensor table, Tensor src, "
          "Tensor idx, Tensor scale, Tensor r2o, Tensor phy, Tensor slots, Tensor(a!) avail, "
          "int refine, Tensor? plan=None) -> (Tensor, Tensor)");
    m.def("lplb_route_ordered_map(Tensor ids, Tensor prefix, Tensor table, Tensor limits) "
          "-> Tensor");
    m.def("lplb_relief_finish_multi(Tensor ids, Tensor prefix, Tensor hist, Tensor table, "
          "Tensor plan, Tensor(a!) avail, int ep_size, int n_weights, int entries, int moves, "
          "int passes) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m)
{
    m.impl("lplb_solve", vllm_ascend::lplb::SolveMeta);
    m.impl("lplb_solve_fused", vllm_ascend::lplb::SolveFusedMeta);
    m.impl("lplb_count_idx", vllm_ascend::lplb::CountIdxMeta);
    m.impl("lplb_map_idx", vllm_ascend::lplb::MapIdxMeta);
    m.impl("lplb_map_idx_translated", vllm_ascend::lplb::MapTranslatedMeta);
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m)
{
    m.impl("lplb_solve", vllm_ascend::lplb::SolveNpu);
    m.impl("lplb_solve_fused", vllm_ascend::lplb::SolveFusedNpu);
    m.impl("lplb_count_idx", vllm_ascend::lplb::CountIdxNpu);
    m.impl("lplb_map_idx", vllm_ascend::lplb::MapIdxNpu);
    m.impl("lplb_map_idx_translated", vllm_ascend::lplb::MapTranslatedNpu);
    m.impl("lplb_route", vllm_ascend::lplb::route);
    m.impl("lplb_route_prepare", vllm_ascend::lplb::prepare);
    m.impl("lplb_route_finish", vllm_ascend::lplb::finish);
    m.impl("lplb_route_ordered_map", vllm_ascend::lplb::ordered);
    m.impl("lplb_relief_finish_multi", vllm_ascend::lplb::ReliefFinishMultiNpu);
}

#endif  // VLLM_ASCEND_LPLB
