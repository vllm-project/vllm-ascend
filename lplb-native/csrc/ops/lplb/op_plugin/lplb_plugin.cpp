#include "../../route_variant.h"
// SPDX-License-Identifier: MIT
// This file is part of the LPLB NPU port; see the LICENSE file in the repository root.

/*!
 * \file lplb_plugin.cpp
 * \brief Torch bindings for the LPLB direct-launch operators (compiled with g++).
 *
 * The wrapper only validates shapes/dtypes, allocates the outputs, selects the
 * current NPU stream and launches the Ascend C kernel; no torch computation is
 * performed on behalf of the operators.
 */

#include <cstdint>
#include <tuple>

#include <ATen/Operators.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_kernel/lplb_launch.h"

namespace {

constexpr int64_t kMaxInt32 = 2147483647;

void CheckNpuInt64Contiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == at::kLong, name, " must be int64");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must live on NPU");
}

void CheckNpuInt32Contiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == at::kInt, name, " must be int32");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must live on NPU");
}

// ---------------------------------------------------------------------------
// count_idx
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> CountIdxMeta(const torch::Tensor& idx, int64_t n_sms,
                                                      int64_t block_dim)
{
    TORCH_CHECK(n_sms > 0, "count_idx: n_sms must be positive");
    TORCH_CHECK(block_dim > 0, "count_idx: block_dim must be positive");
    auto total = torch::empty({LPLB_N_LOGICAL}, idx.options().dtype(torch::kInt32));
    auto matrix = torch::empty({n_sms, LPLB_N_LOGICAL}, idx.options().dtype(torch::kInt32));
    return {total, matrix};
}

std::tuple<torch::Tensor, torch::Tensor> CountIdxNpu(const torch::Tensor& idx, int64_t n_sms,
                                                     int64_t block_dim)
{
    CheckNpuInt64Contiguous(idx, "count_idx: idx");
    TORCH_CHECK(n_sms <= kMaxInt32 && block_dim <= kMaxInt32,
                "count_idx: scalar out of int32 range");
    TORCH_CHECK(idx.numel() <= kMaxInt32, "count_idx: idx is too large");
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
        launch_lplb_count_idx(idx_ptr, matrix_ptr, total_ptr, n_elements, n_sms32, align,
                              stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("LplbCountIdx", acl_call);
    return {total, matrix};
}

// ---------------------------------------------------------------------------
// map_idx
// ---------------------------------------------------------------------------
torch::Tensor MapIdxMeta(const torch::Tensor& mapping_idx, const torch::Tensor&,
                         const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                         int64_t, int64_t)
{
    return torch::empty_like(mapping_idx);
}

torch::Tensor MapIdxImpl(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                        const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                        const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim, const torch::Tensor& translate)
{
    CheckNpuInt64Contiguous(mapping_idx, "map_idx: mapping_idx");
    TORCH_CHECK(o_weight.scalar_type() == at::kFloat, "map_idx: o_weight must be float32");
    TORCH_CHECK(o_weight.is_contiguous(), "map_idx: o_weight must be contiguous");
    TORCH_CHECK(o_weight.device().type() == c10::DeviceType::PrivateUse1,
                "map_idx: o_weight must live on NPU");
    CheckNpuInt32Contiguous(local_workload_by_sm, "map_idx: local_workload_by_sm");
    CheckNpuInt32Contiguous(o2r, "map_idx: o2r");
    CheckNpuInt32Contiguous(phy2log, "map_idx: phy2log");

    TORCH_CHECK(o_weight.dim() == 3,
                "map_idx: o_weight must be (n_group, group_size, dup_per_rank)");
    TORCH_CHECK(o2r.dim() == 2, "map_idx: o2r must be (group_size, dup_per_rank)");
    TORCH_CHECK(phy2log.dim() == 1, "map_idx: phy2log must be 1-D");
    TORCH_CHECK(local_workload_by_sm.dim() == 2,
                "map_idx: local_workload_by_sm must be 2-D");
    TORCH_CHECK(n_sms > 0 && block_dim > 0, "map_idx: n_sms and block_dim must be positive");
    TORCH_CHECK(n_sms <= kMaxInt32 && block_dim <= kMaxInt32,
                "map_idx: scalar out of int32 range");
    TORCH_CHECK(mapping_idx.numel() <= kMaxInt32, "map_idx: mapping_idx is too large");

    const int64_t n_group = o_weight.size(0);
    const int64_t group_size = o_weight.size(1);
    const int64_t dup_per_rank = o_weight.size(2);
    TORCH_CHECK(group_size == LPLB_GROUP_SIZE && dup_per_rank == LPLB_DUP_PER_RANK,
                "map_idx: only GROUP_SIZE=", LPLB_GROUP_SIZE,
                " and DUP_PER_RANK=", LPLB_DUP_PER_RANK, " are instantiated");
    TORCH_CHECK(o2r.size(0) == group_size && o2r.size(1) == dup_per_rank,
                "map_idx: o2r shape mismatch");

    const int64_t ep_size = n_group * group_size;
    TORCH_CHECK(ep_size > 0 && LPLB_N_LOGICAL % ep_size == 0,
                "map_idx: inconsistent topology");
    const int64_t n_local_logical = LPLB_N_LOGICAL / ep_size;
    TORCH_CHECK(phy2log.numel() % ep_size == 0,
                "map_idx: phy2log length is not a multiple of ep_size");
    const int64_t n_local_experts = phy2log.numel() / ep_size;
    const int64_t extra_local = n_local_experts - n_local_logical;
    TORCH_CHECK(extra_local >= 0 && extra_local % LPLB_DUP_PER_RANK == 0,
                "map_idx: inconsistent redundant expert count");
    const int64_t n_combined = extra_local / LPLB_DUP_PER_RANK;

    TORCH_CHECK(local_workload_by_sm.size(0) == n_sms &&
                    local_workload_by_sm.size(1) == LPLB_N_LOGICAL,
                "map_idx: local_workload_by_sm must be (n_sms, ", LPLB_N_LOGICAL, ")");

    const c10::OptionalDeviceGuard guard(mapping_idx.device());
    const bool translated = translate.defined();
    if (translated) {
        CheckNpuInt64Contiguous(translate, "map_idx_translated: translate");
        TORCH_CHECK(translate.device() == mapping_idx.device() && translate.dim() == 1 &&
                    translate.numel() == phy2log.numel(), "map_idx_translated: table mismatch");
    }
    auto mapped = translated ? torch::empty_like(mapping_idx, mapping_idx.options().dtype(torch::kInt32))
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
            launch_lplb_map_translated(idx_ptr, weight_ptr, workload_ptr, o2r_ptr, phy2log_ptr, out_ptr, static_cast<GM_ADDR>(translate.data_ptr()),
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
    return MapIdxImpl(mapping_idx, o_weight, local_workload_by_sm, o2r, phy2log, n_sms, block_dim, {});
}

torch::Tensor MapTranslatedNpu(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                        const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                        const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim, const torch::Tensor& translate)
{
    return MapIdxImpl(mapping_idx, o_weight, local_workload_by_sm, o2r, phy2log, n_sms, block_dim, translate);
}

torch::Tensor MapTranslatedMeta(const torch::Tensor& mapping_idx, const torch::Tensor& o_weight,
                        const torch::Tensor& local_workload_by_sm, const torch::Tensor& o2r,
                        const torch::Tensor& phy2log, int64_t n_sms, int64_t block_dim, const torch::Tensor& translate)
{
    return torch::empty_like(mapping_idx, mapping_idx.options().dtype(torch::kInt32));
}

}  // namespace

// ---------------------------------------------------------------------------
// Operator registration (schema + Meta + PrivateUse1 backends)
// ---------------------------------------------------------------------------
TORCH_LIBRARY_FRAGMENT(lplb_npu, m)
{
    m.def("map_idx_translated(Tensor mapping_idx, Tensor o_weight, Tensor local_workload_by_sm, Tensor o2r, Tensor phy2log, int n_sms, int block_dim, Tensor translate) -> Tensor");
    m.def("count_idx(Tensor idx, int n_sms, int block_dim=256) -> (Tensor, Tensor)");
    m.def(
        "map_idx(Tensor mapping_idx, Tensor o_weight, Tensor local_workload_by_sm, Tensor o2r, "
        "Tensor phy2log, int n_sms, int block_dim=256) -> Tensor");
}

TORCH_LIBRARY_IMPL(lplb_npu, Meta, m)
{
    m.impl("count_idx", CountIdxMeta);
    m.impl("map_idx_translated", MapTranslatedMeta);
    m.impl("map_idx", MapIdxMeta);
}

TORCH_LIBRARY_IMPL(lplb_npu, PrivateUse1, m)
{
    m.impl("count_idx", CountIdxNpu);
    m.impl("map_idx_translated", MapTranslatedNpu);
    m.impl("map_idx", MapIdxNpu);
}

#include "../../solve/op_kernel/solve_launch.h"
extern "C" void real_count(GM_ADDR,GM_ADDR,int,int,int,void*);
extern "C" void real_prefix(GM_ADDR,GM_ADDR,int,void*);
extern "C" void real_map(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,int,void*);
extern "C" void route_scale(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,int,bool,void*);
extern "C" void route_groups(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,GM_ADDR,void*);
#if LPLB_INLINE_WORKLOAD
extern "C" void route_groups_from_hist(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,void*);
#endif


namespace {
using T = at::Tensor;
using Pair = std::tuple<T,T>;
GM_ADDR ptr(const T& t) { return static_cast<GM_ADDR>(t.data_ptr()); }
void checkIds(const T& ids) {
    TORCH_CHECK(ids.is_contiguous() && ids.scalar_type()==at::kInt &&
                ids.device().type()==c10::DeviceType::PrivateUse1 && ids.numel()>0 &&
                ids.numel()<=INT32_MAX/499, "route: expected contiguous NPU int32 IDs within count range");
}
void checkTensor(const T& t,const T& ids,at::ScalarType dt,int64_t n) {
    TORCH_CHECK(t.device()==ids.device() && t.scalar_type()==dt && t.is_contiguous() &&
                t.numel()==n, "route: invalid input tensor");
}
Pair prepare(const T& ids, int64_t experts) {
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    TORCH_CHECK(experts>0 && experts<=512 && experts%8==0,"route: invalid histogram width");
    auto matrix=at::empty({24,experts},ids.options());
    auto hist=at::empty({experts},ids.options());
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbRoutePrepare",[=]() -> int {
        real_count(ptr(ids),ptr(matrix),ids.numel(),experts,0,stream);
        real_prefix(ptr(matrix),ptr(hist),experts,stream);
        return 0;
    });
    return {hist,matrix};
}
Pair routeImpl(const T& ids,const T& matrix,const T& hist,const T& table,const T& src,
               const T& idx,const T& scale,const T& r2o,const T& phy,const T& slots,
               const T& avail,int64_t refine,bool full,const c10::optional<T>& plan) {
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    TORCH_CHECK(r2o.dim()==2 && (r2o.size(0)==8 || r2o.size(0)==16) && r2o.size(1)==2, "route: unsupported native geometry");
    TORCH_CHECK(table.dim()==2 && table.size(0)==3 && table.size(1)>0 && table.size(1)<=512 && table.size(1)%8==0,"route: invalid tables");
    const int ep=r2o.size(0), experts=table.size(1);
    if (plan.has_value()) {
        const int64_t edges = r2o.numel();
        const int64_t stride = ((2 * edges + ep + 2 + 7) / 8) * 8;
        const int64_t words = ((edges + 7) / 8) * 8 + (ep + edges) * stride;
        checkTensor(*plan, ids, at::kInt, words);
    }
    const int n=ids.numel(), nw=src.numel();
    TORCH_CHECK(nw>=1 && nw<=32*ep && refine>=1 && refine<=5,"route: invalid solve geometry");
    checkTensor(table,ids,at::kInt,3*experts); checkTensor(src,ids,at::kInt,nw);
    checkTensor(idx,ids,at::kInt,nw); checkTensor(scale,ids,at::kFloat,nw);
    checkTensor(r2o,ids,at::kInt,ep*2); checkTensor(slots,ids,at::kInt,ep*2);
    checkTensor(phy,ids,at::kInt,34*ep); checkTensor(avail,ids,at::kInt,1);
    checkTensor(matrix,ids,at::kInt,24*experts);
    if(!full) checkTensor(hist,ids,at::kInt,experts);
    auto result=at::empty_like(ids);
    auto fp=ids.options().dtype(at::kFloat);
    auto global=(!full && LPLB_INLINE_WORKLOAD) ? T{} : at::empty({32*ep},fp);
    auto probs=at::empty({2*ep},fp), ow=at::empty({2*ep},fp);
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbRoute64",[=]() -> int {
        if(full) real_count(ptr(ids),ptr(matrix),n,experts,0,stream);
#if LPLB_INLINE_WORKLOAD
        if (!full) {
            route_groups_from_hist(ptr(hist),ptr(r2o),ptr(phy),ptr(avail),ptr(probs),ptr(slots),
                ptr(ow),ep,refine,plan.has_value() ? ptr(*plan) : nullptr,
                ptr(src),ptr(idx),ptr(scale),nw,experts,stream);
        } else
#endif
        {
            route_scale(full ? ptr(matrix) : ptr(hist),ptr(src),ptr(idx),ptr(scale),ptr(global),
                        ptr(ow),nw,ep,experts,full,stream);
            route_groups(ptr(global),ptr(r2o),ptr(phy),ptr(avail),ptr(probs),ptr(slots),ptr(ow),ep,refine,plan.has_value() ? ptr(*plan) : nullptr,stream);
        }
        real_map(ptr(ids),ptr(matrix),ptr(table),ptr(ow),ptr(result),n,experts,2*ep,stream);
        return 0;
    });
    return {result,ow};
}
Pair route(const T& ids,const T& table,const T& src,const T& idx,const T& scale,
           const T& r2o,const T& phy,const T& slots,const T& avail,int64_t refine,const c10::optional<T>& plan) {
    return routeImpl(ids,at::empty({24,table.size(1)},ids.options()),{},table,src,idx,scale,r2o,phy,slots,avail,refine,true,plan);
}
Pair finish(const T& ids,const T& matrix,const T& hist,const T& table,const T& src,
            const T& idx,const T& scale,const T& r2o,const T& phy,const T& slots,const T& avail,int64_t refine,const c10::optional<T>& plan) {
    return routeImpl(ids,matrix,hist,table,src,idx,scale,r2o,phy,slots,avail,refine,false,plan);
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(lplb_npu, m) {
    m.def("route(Tensor ids, Tensor table, Tensor src, Tensor idx, Tensor scale, Tensor r2o, Tensor phy, Tensor slots, Tensor(a!) avail, int refine, Tensor? plan=None) -> (Tensor, Tensor)");
    m.def("route_prepare(Tensor ids, int experts) -> (Tensor, Tensor)");
    m.def("route_finish(Tensor ids, Tensor matrix, Tensor hist, Tensor table, Tensor src, Tensor idx, Tensor scale, Tensor r2o, Tensor phy, Tensor slots, Tensor(a!) avail, int refine, Tensor? plan=None) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(lplb_npu, PrivateUse1, m) {
    m.impl("route",route); m.impl("route_prepare",prepare); m.impl("route_finish",finish);
}

extern "C" void ordered_map(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,int,int,void*);
namespace {
T ordered(const T& ids,const T& prefix,const T& table,const T& limits) {
    checkIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    int experts=limits.numel();
    TORCH_CHECK(experts>0 && experts<=512 && experts%8==0, "ordered map: invalid width");
    checkTensor(prefix,ids,at::kInt,24*experts);
    checkTensor(table,ids,at::kInt,3*experts);
    checkTensor(limits,ids,at::kInt,experts);
    auto out=at::empty_like(ids);
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LplbOrderedMap",[=]() -> int {
        ordered_map(ptr(ids),ptr(prefix),ptr(table),ptr(limits),ptr(out),ids.numel(),experts,stream);
        return 0;
    });
    return out;
}
}
TORCH_LIBRARY_FRAGMENT(lplb_npu, m) {
    m.def("route_ordered_map(Tensor ids, Tensor prefix, Tensor table, Tensor limits) -> Tensor");
}
TORCH_LIBRARY_IMPL(lplb_npu, PrivateUse1, m) { m.impl("route_ordered_map",ordered); }
