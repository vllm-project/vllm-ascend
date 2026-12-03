#include <ATen/Operators.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include <tuple>
#include <climits>
using Addr=unsigned char*;
extern "C" void route_relief_from_hist(Addr,Addr,Addr,Addr,int,int,int,int,int,void*);
extern "C" void real_map(Addr,Addr,Addr,Addr,Addr,int,int,int,void*);
extern "C" void route_relief_from_hist_multi(Addr,Addr,Addr,Addr,int,int,int,int,int,int,void*);
extern "C" void real_map_multi(Addr,Addr,Addr,Addr,Addr,int,int,int,void*);
namespace {
using T=at::Tensor;
Addr ptr(const T& x) {return static_cast<Addr>(x.data_ptr());}
void check(const T& x,const T& hist) {
    TORCH_CHECK(x.device()==hist.device() && x.is_contiguous() && x.scalar_type()==at::kInt,"Relief requires contiguous int32 on one NPU");
}
int validate(const T& h,const T& plan,const T& av,int64_t g,int64_t n,int64_t p) {
    TORCH_CHECK(h.device().type()==c10::DeviceType::PrivateUse1 && h.dim()==1 && plan.dim()==1 && av.numel()==1);
    check(h,h);check(plan,h);check(av,h);
    const int64_t e=h.numel(), extra=plan.numel()-e;
    TORCH_CHECK(e>0 && e<=INT_MAX && extra>=0 && extra%4==0 && extra/4<=e && g>0 && n>=extra/4 && p>0 && p<=INT_MAX,"invalid Relief geometry");
    TORCH_CHECK(g<=INT_MAX && n<=INT_MAX && 4*(2*e+extra+n)+8*(g+extra/4)+224<=160*1024,"Relief exceeds the device UB capacity");
    return int(extra/4);
}
T solve(const T& h,const T& plan,const T& av,int64_t g,int64_t n,int64_t p){
    int ne=validate(h,plan,av,g,n,p);
    c10::OptionalDeviceGuard guard(h.device());
    auto w=at::empty({n},h.options().dtype(at::kFloat));
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LPLBReliefSolve",[=]()->int{
        route_relief_from_hist(ptr(h),ptr(plan),ptr(av),ptr(w),g,h.numel(),ne,n,p,stream);return 0;
    });
    return w;
}
std::tuple<T,T> finish(const T& ids,const T& prefix,const T& h,const T& table,const T& plan,const T& av,int64_t g,int64_t n,int64_t p){
    int ne=validate(h,plan,av,g,n,p);check(ids,h);check(prefix,h);check(table,h);
    const int e=h.numel();
    TORCH_CHECK(e<=512 && e%8==0 && table.dim()==2 && table.size(0)==3 && table.size(1)==e && prefix.numel()==24*e && ids.numel()>0 && ids.numel()<=INT_MAX/499,"invalid base map arguments");
    c10::OptionalDeviceGuard guard(h.device());
    auto w=at::empty({n},h.options().dtype(at::kFloat));auto out=at::empty_like(ids);
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LPLBReliefFinish",[=]()->int{
        route_relief_from_hist(ptr(h),ptr(plan),ptr(av),ptr(w),g,e,ne,n,p,stream);
        real_map(ptr(ids),ptr(prefix),ptr(table),ptr(w),ptr(out),ids.numel(),e,n,stream);
        return 0;
    });
    return {out,w};
}

// Multi-replica contract: plan = replica_start[E+1] + replica_rank[T] +
// replica_slot[T] + move_a[M] + move_b[M]; map table = [8,E]. K_e in [1,4]
// (kernel hard cap; the planner degrades larger groups to static binding
// before building the plan). T entries, M pairwise moves (<=4*T for K<=4).
int validate_multi(const T& h,const T& plan,const T& av,int64_t g,int64_t n,int64_t p,int64_t t,int64_t m) {
    TORCH_CHECK(h.device().type()==c10::DeviceType::PrivateUse1 && h.dim()==1 && plan.dim()==1 && av.numel()==1);
    check(h,h);check(plan,h);check(av,h);
    const int64_t e=h.numel();
    TORCH_CHECK(e>0 && e<=INT_MAX && t>=e && t<=4*e && m>=0 && m<=4*t
        && plan.numel()==e+1+2*t+2*m && g>0 && g<=INT_MAX && n>=0 && n<=INT_MAX && p>0 && p<=INT_MAX,
        "invalid Relief multi geometry");
    TORCH_CHECK(4*(e+1+2*t+2*m)+4*e+8*g+8*(t+1)+4*t+4*(n+1)+32+224<=160*1024,
        "Relief multi exceeds the device UB capacity");
    return 0;
}
T solve_multi(const T& h,const T& plan,const T& av,int64_t g,int64_t n,int64_t t,int64_t m,int64_t p){
    validate_multi(h,plan,av,g,n,p,t,m);
    c10::OptionalDeviceGuard guard(h.device());
    auto w=at::empty({n},h.options().dtype(at::kFloat));
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LPLBReliefSolveMulti",[=]()->int{
        route_relief_from_hist_multi(ptr(h),ptr(plan),ptr(av),ptr(w),g,h.numel(),t,m,n,p,stream);return 0;
    });
    return w;
}
std::tuple<T,T> finish_multi(const T& ids,const T& prefix,const T& h,const T& table,const T& plan,const T& av,
    int64_t g,int64_t n,int64_t t,int64_t m,int64_t p){
    validate_multi(h,plan,av,g,n,p,t,m);check(ids,h);check(prefix,h);check(table,h);
    const int e=h.numel();
    TORCH_CHECK(e<=512 && e%8==0 && table.dim()==2 && table.size(0)==8 && table.size(1)==e
        && prefix.numel()==24*e && ids.numel()>0 && ids.numel()<=INT_MAX/499,"invalid multi map arguments");
    c10::OptionalDeviceGuard guard(h.device());
    auto w=at::empty({n},h.options().dtype(at::kFloat));auto out=at::empty_like(ids);
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("LPLBReliefFinishMulti",[=]()->int{
        route_relief_from_hist_multi(ptr(h),ptr(plan),ptr(av),ptr(w),g,e,t,m,n,p,stream);
        real_map_multi(ptr(ids),ptr(prefix),ptr(table),ptr(w),ptr(out),ids.numel(),e,n,stream);
        return 0;
    });
    return {out,w};
}
}
TORCH_LIBRARY_FRAGMENT(lplb_npu,m) {
    m.def("relief_solve(Tensor hist, Tensor plan, Tensor(a!) avail, int ep_size, int n_weights, int passes) -> Tensor");
    m.def("relief_finish(Tensor ids, Tensor prefix, Tensor hist, Tensor table, Tensor plan, Tensor(a!) avail, int ep_size, int n_weights, int passes) -> (Tensor, Tensor)");
    m.def("relief_solve_multi(Tensor hist, Tensor plan, Tensor(a!) avail, int ep_size, int n_weights, int entries, int moves, int passes) -> Tensor");
    m.def("relief_finish_multi(Tensor ids, Tensor prefix, Tensor hist, Tensor table, Tensor plan, Tensor(a!) avail, int ep_size, int n_weights, int entries, int moves, int passes) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(lplb_npu,PrivateUse1,m) {
    m.impl("relief_solve",solve);m.impl("relief_finish",finish);
    m.impl("relief_solve_multi",solve_multi);m.impl("relief_finish_multi",finish_multi);
}
