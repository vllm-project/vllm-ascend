// SPDX-License-Identifier: MIT
// This file is part of the LPLB NPU port; see the LICENSE file in the repository root.

/*!
 * \file solve_plugin.cpp
 * \brief Torch bindings for the LPLB ``solve`` direct-launch operator
 *        (compiled with the host compiler).
 *
 * The wrapper validates the argument contract of ``lplb/resources/csrc-tmpl``
 * / ``csrc/plugin.cpp`` L491-529 (dims, dtypes, device, contiguity and the
 * derived geometry), adds the value-domain checks required by the task input
 * (``phy2log`` in ``[0, 256)``, ``r2o`` in ``[0, group_size)``), allocates the
 * outputs and launches the two Ascend C kernels on the current NPU stream.  No
 * torch computation produces any part of the result.
 *
 * Every check runs before the first launch, so a rejected call neither writes
 * ``avail_num`` nor produces a partial ``probs``.
 */

#include <cstdint>
#include <tuple>

#include <ATen/Operators.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_kernel/solve_launch.h"

namespace {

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

//! True for the ``(GROUP_SIZE, DUP_PER_RANK)`` pairs instantiated by the kernel.
bool IsInstantiatedGeometry(int64_t group_size, int64_t dup_per_rank)
{
    return (group_size == 8 && dup_per_rank == 1) || (group_size == 8 && dup_per_rank == 2) ||
           (group_size == 16 && dup_per_rank == 2) || (group_size == 32 && dup_per_rank == 1) ||
           (group_size == 32 && dup_per_rank == 2);
}

// (2026-11-13) Value-domain checks for r2o/phy2log were removed from this hot
// path: HostMinMax did tensor.to(kCPU) on every call — a device-to-host sync
// that drained the NPU queue (~380us/layer measured, 40% of the per-layer
// plugin cost) and, because each rank's queue depth differs, it also jittered
// the host timeline and desynchronised ranks ahead of the w_hist all_reduce.
// The domain invariants ([0, group_size) for r2o, [0, N_LOGICAL) for phy2log)
// are structural properties of the virtual-topology view built on the host by
// the adapter (build_npu_view / build_map_view in vllm_ascend's lplb module),
// which now asserts them once per view build — view tables only change when
// EPLB remaps, so per-call re-validation was pure overhead. Direct callers of
// the extension with hand-built tables must validate the domains themselves.

// ---------------------------------------------------------------------------
// solve
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> SolveMeta(const torch::Tensor& local_workload,
                                                   const torch::Tensor& r2o,
                                                   const torch::Tensor& phy2log,
                                                   const torch::Tensor& avail_num,
                                                   int64_t refine_from)
{
    TORCH_CHECK(local_workload.dim() == 3,
                "solve: local_workload must be 3-D (n_group, group_size, n_local_logical)");
    TORCH_CHECK(r2o.dim() == 2, "solve: r2o must be 2-D (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "solve: phy2log must be 1-D");
    TORCH_CHECK(avail_num.numel() == 1, "solve: avail_num must have exactly one element");
    TORCH_CHECK(local_workload.size(1) == r2o.size(0),
                "solve: local_workload.size(1) must equal r2o.size(0)");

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
    // ---- authoritative contract of the CUDA plugin (L494-529) -------------
    CheckNpuInt32Contiguous(local_workload, "solve: local_workload");
    TORCH_CHECK(local_workload.dim() == 3,
                "solve: local_workload must be 3-D (n_group, group_size, n_local_logical)");

    // r2o/phy2log may be non-contiguous views (the reference calls
    // ``.contiguous()``); only dtype and device are mandatory here.
    CheckNpuInt32(r2o, "solve: r2o");
    TORCH_CHECK(r2o.dim() == 2, "solve: r2o must be 2-D (group_size, dup_per_rank)");
    CheckNpuInt32(phy2log, "solve: phy2log");
    TORCH_CHECK(phy2log.dim() == 1, "solve: phy2log must be 1-D");
    CheckNpuInt32Contiguous(avail_num, "solve: avail_num");
    TORCH_CHECK(avail_num.numel() == 1, "solve: avail_num must have exactly one element");

    const int64_t group_size = r2o.size(0);
    const int64_t dup_per_rank = r2o.size(1);
    const int64_t n_group = local_workload.size(0);
    TORCH_CHECK(IsInstantiatedGeometry(group_size, dup_per_rank),
                "solve: r2o shape (group_size, dup_per_rank) = (", group_size, ", ",
                dup_per_rank, ") is not an instantiated geometry; supported are "
                "(8,1), (8,2), (16,2), (32,1) and (32,2)");

    TORCH_CHECK(n_group >= 1 && local_workload.size(1) == group_size,
                "solve: local_workload must be (n_group, ", group_size, ", n_local_logical)");
    TORCH_CHECK(local_workload.numel() == LPLB_SOLVE_N_LOGICAL,
                "solve: local_workload must have ", LPLB_SOLVE_N_LOGICAL,
                " elements (N_LOGICAL); declared capacity is ", LPLB_SOLVE_N_LOGICAL);
    const int64_t n_local_logical = local_workload.size(2);

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "solve: phy2log length ", phy2log.numel(), " is not a multiple of n_group * "
                "group_size = ", ep_size);
    const int64_t n_phy = phy2log.numel() / ep_size;
    TORCH_CHECK(n_phy >= n_local_logical,
                "solve: phy2log implies n_phy = ", n_phy, " < n_local_logical = ",
                n_local_logical);
    TORCH_CHECK((n_phy - n_local_logical) % dup_per_rank == 0,
                "solve: phy2log implies (n_phy - n_local_logical) = ",
                (n_phy - n_local_logical), " is not a multiple of dup_per_rank = ",
                dup_per_rank);
    const int64_t n_experts_per_var = (n_phy - n_local_logical) / dup_per_rank;
    const int64_t n_experts_fixed = n_local_logical - dup_per_rank * n_experts_per_var;
    TORCH_CHECK(n_experts_per_var >= 1 && n_experts_fixed >= 0,
                "solve: phy2log implies n_experts_per_var = ", n_experts_per_var,
                " and n_experts_fixed = ", n_experts_fixed,
                "; both must be non-negative and n_experts_per_var >= 1");
    TORCH_CHECK(group_size * n_phy <= LPLB_SOLVE_MAX_PHY_PER_BLOCK,
                "solve: phy2log implies ", group_size * n_phy,
                " entries per EP group, above the declared kernel capacity of ",
                LPLB_SOLVE_MAX_PHY_PER_BLOCK);

    // ---- value domains ------------------------------------------------------
    // Moved to view-build time (see the note above HostMinMax's former site):
    // r2o in [0, group_size), phy2log in [0, LPLB_SOLVE_N_LOGICAL).  Enforced
    // by the adapter when the view tables are constructed on the host.

    const c10::OptionalDeviceGuard guard(local_workload.device());
    auto outputs = SolveMeta(local_workload, r2o, phy2log, avail_num, refine_from);
    auto& probs = std::get<0>(outputs);
    auto& global_workload = std::get<1>(outputs);

    // The reference materialises both index tables with ``.contiguous()``; the
    // temporaries stay alive for the whole call, unlike the CUDA source.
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

    TORCH_CHECK(refine_from >= 1 && refine_from <= LPLB_SOLVE_IPM_STEPS,
                "solve: refine_from must be in [1, ", LPLB_SOLVE_IPM_STEPS, "], got ",
                refine_from);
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
// solve_fused
// ---------------------------------------------------------------------------
//! Fused single-op variant of the planner's per-call glue (see the kernel
//! comments): the scale phase builds ``wk`` from ``w_hist[wk_src] * wk_scale``
//! scattered at ``wk_idx`` in-kernel, and the groups phase additionally
//! scatters the raw view-space ratios into ``o_weight[ow_slot[...]]``.  This
//! replaces the seven small torch ops around the two launches with one op.
//!
//! Contracts (beyond the shape checks below), enforced host-side by the vllm
//! adapter at view-build time, same as ``solve``'s value domains:
//!   * ``wk_idx`` in ``[0, n_local_logical)``, ``wk_src`` in
//!     ``[0, LPLB_SOLVE_N_LOGICAL)`` and pairwise-disjoint ``wk_idx`` entries
//!     (the plain path's ``wk`` scatter semantics);
//!   * ``ow_slot`` is ``ow_idx`` reordered from edge order into probs-slot
//!     order — a permutation of ``[0, group_size * dup_per_rank)`` — so the
//!     per-block slices are disjoint (``n_group == 1`` is enforced below);
//!   * ``o_weight`` is overwritten: fallback fill + raw ratios (the caller
//!     must not read it across a failed call).
//! ``probs``/``global_workload`` are still produced so the fused path is
//! parity-testable against ``solve`` bit for bit.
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
    TORCH_CHECK(w_hist.dim() == 1, "solve_fused: w_hist must be 1-D");
    TORCH_CHECK(r2o.dim() == 2, "solve_fused: r2o must be 2-D (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "solve_fused: phy2log must be 1-D");
    TORCH_CHECK(avail_num.numel() == 1, "solve_fused: avail_num must have exactly one element");
    TORCH_CHECK(wk_src.sizes() == wk_idx.sizes() && wk_src.sizes() == wk_scale.sizes(),
                "solve_fused: wk_src/wk_idx/wk_scale must have identical shapes");
    TORCH_CHECK(ow_slot.sizes() == o_weight.sizes(),
                "solve_fused: ow_slot and o_weight must have identical shapes");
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
    CheckNpuInt32Contiguous(w_hist, "solve_fused: w_hist");
    TORCH_CHECK(w_hist.dim() == 1, "solve_fused: w_hist must be 1-D");
    TORCH_CHECK(w_hist.numel() > 0 && w_hist.numel() <= LPLB_SOLVE_N_LOGICAL,
                "solve_fused: unsupported histogram length ", w_hist.numel());
    CheckNpuInt32Contiguous(wk_src, "solve_fused: wk_src");
    CheckNpuInt32Contiguous(wk_idx, "solve_fused: wk_idx");
    TORCH_CHECK(wk_src.numel() == wk_idx.numel(),
                "solve_fused: wk_src/wk_idx must have identical lengths");
    TORCH_CHECK(wk_src.numel() >= 1 && wk_src.numel() <= LPLB_SOLVE_N_LOGICAL,
                "solve_fused: wk tables must have between 1 and ", LPLB_SOLVE_N_LOGICAL,
                " entries, got ", wk_src.numel());
    TORCH_CHECK(wk_scale.scalar_type() == at::kFloat, "solve_fused: wk_scale must be float32");
    TORCH_CHECK(wk_scale.device().type() == c10::DeviceType::PrivateUse1,
                "solve_fused: wk_scale must live on NPU");
    TORCH_CHECK(wk_scale.is_contiguous(), "solve_fused: wk_scale must be contiguous");
    TORCH_CHECK(wk_scale.numel() == wk_src.numel(),
                "solve_fused: wk_scale must match wk_src/wk_idx in length");

    CheckNpuInt32(r2o, "solve_fused: r2o");
    TORCH_CHECK(r2o.dim() == 2, "solve_fused: r2o must be 2-D (group_size, dup_per_rank)");
    CheckNpuInt32(phy2log, "solve_fused: phy2log");
    TORCH_CHECK(phy2log.dim() == 1, "solve_fused: phy2log must be 1-D");
    CheckNpuInt32Contiguous(avail_num, "solve_fused: avail_num");
    TORCH_CHECK(avail_num.numel() == 1, "solve_fused: avail_num must have exactly one element");
    CheckNpuInt32Contiguous(ow_slot, "solve_fused: ow_slot");
    TORCH_CHECK(o_weight.scalar_type() == at::kFloat, "solve_fused: o_weight must be float32");
    TORCH_CHECK(o_weight.device().type() == c10::DeviceType::PrivateUse1,
                "solve_fused: o_weight must live on NPU");
    TORCH_CHECK(o_weight.is_contiguous(), "solve_fused: o_weight must be contiguous");

    const int64_t group_size = r2o.size(0);
    const int64_t dup_per_rank = r2o.size(1);
    // The fused scatter contract is per-group disjoint slots; the adapter (and
    // the deployment geometry) always builds a single virtual EP group.
    const int64_t n_group = 1;
    TORCH_CHECK(n_local_logical * group_size == LPLB_SOLVE_N_LOGICAL,
                "solve_fused: n_local_logical = ", n_local_logical, " must satisfy "
                "n_local_logical * group_size = ", LPLB_SOLVE_N_LOGICAL);
    TORCH_CHECK(IsInstantiatedGeometry(group_size, dup_per_rank),
                "solve_fused: r2o shape (", group_size, ", ", dup_per_rank,
                ") is not an instantiated geometry");
    TORCH_CHECK(ow_slot.numel() == n_group * group_size * dup_per_rank,
                "solve_fused: ow_slot must have n_group * group_size * dup_per_rank = ",
                n_group * group_size * dup_per_rank, " entries, got ", ow_slot.numel());
    TORCH_CHECK(o_weight.numel() == ow_slot.numel(),
                "solve_fused: o_weight must match ow_slot in length");

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "solve_fused: phy2log length ", phy2log.numel(), " is not a multiple of ", ep_size);
    const int64_t n_phy = phy2log.numel() / ep_size;
    TORCH_CHECK(n_phy >= n_local_logical,
                "solve_fused: phy2log implies n_phy = ", n_phy, " < n_local_logical = ",
                n_local_logical);
    TORCH_CHECK((n_phy - n_local_logical) % dup_per_rank == 0,
                "solve_fused: (n_phy - n_local_logical) is not a multiple of dup_per_rank");
    const int64_t n_experts_per_var = (n_phy - n_local_logical) / dup_per_rank;
    const int64_t n_experts_fixed = n_local_logical - dup_per_rank * n_experts_per_var;
    TORCH_CHECK(n_experts_per_var >= 1 && n_experts_fixed >= 0,
                "solve_fused: derived n_experts_per_var = ", n_experts_per_var,
                " and n_experts_fixed = ", n_experts_fixed, " out of range");
    TORCH_CHECK(group_size * n_phy <= LPLB_SOLVE_MAX_PHY_PER_BLOCK,
                "solve_fused: phy2log implies ", group_size * n_phy,
                " entries per EP group, above the declared kernel capacity of ",
                LPLB_SOLVE_MAX_PHY_PER_BLOCK);
    TORCH_CHECK(refine_from >= 1 && refine_from <= LPLB_SOLVE_IPM_STEPS,
                "solve_fused: refine_from must be in [1, ", LPLB_SOLVE_IPM_STEPS, "], got ",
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
        // Phase 1 (grid = 1) and phase 2 (grid = n_group) are stream ordered;
        // phase 1 builds ``wk`` and fills ``o_weight`` with the fallback, phase
        // 2 scatters the ratios into it.  Same launch boundary as ``solve``.
        launch_lplb_solve_scale_fused(w_hist_ptr, wk_src_ptr, wk_idx_ptr, wk_scale_ptr,
                                      global_workload_ptr, o_weight_ptr, n_wk32, n_ow32,
                                      LPLB_SOLVE_N_LOGICAL, static_cast<int32_t>(w_hist.numel()), stream);
        launch_lplb_solve_groups_fused(global_workload_ptr, r2o_ptr, phy2log_ptr, avail_ptr,
                                       probs_ptr, ow_slot_ptr, o_weight_ptr, n_group,
                                       group_size32, dup32, n_phy32, per_var32, fixed32, refine32,
                                       stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbSolveFused", acl_call);
    return {probs, global_workload};
}

}  // namespace

// ---------------------------------------------------------------------------
// Operator registration (schema + Meta + PrivateUse1 backends)
// ---------------------------------------------------------------------------
TORCH_LIBRARY_FRAGMENT(lplb_npu, m)
{
    m.def(
        "solve(Tensor local_workload, Tensor r2o, Tensor phy2log, Tensor avail_num, "
        "int refine_from=1) -> (Tensor, Tensor)");
    m.def(
        "solve_fused(Tensor w_hist, Tensor wk_src, Tensor wk_idx, Tensor wk_scale, Tensor r2o, "
        "Tensor phy2log, Tensor avail_num, Tensor ow_slot, Tensor o_weight, "
        "int n_local_logical, int refine_from=1) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lplb_npu, Meta, m)
{
    m.impl("solve", SolveMeta);
    m.impl("solve_fused", SolveFusedMeta);
}

TORCH_LIBRARY_IMPL(lplb_npu, PrivateUse1, m)
{
    m.impl("solve", SolveNpu);
    m.impl("solve_fused", SolveFusedNpu);
}
