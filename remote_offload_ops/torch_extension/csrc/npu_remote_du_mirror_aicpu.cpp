// SPDX-License-Identifier: Apache-2.0
#include "copy_sfa_runtime.h"

#ifndef ENABLE_MIRROR_AICPU
#define ENABLE_MIRROR_AICPU 0
#endif

#if ENABLE_MIRROR_AICPU
#include "c8_ops_common.h"
#include "../../csrc/src/copy_sfa_mtp_c8/op_kernel_aicpu/copy_sfa_mirror_aicpu_args.h"
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <limits.h>

namespace {
using namespace copy_sfa_aicpu;
struct Kernel { aclrtBinHandle binary=nullptr; aclrtFuncHandle function=nullptr; };
// 同一进程可有不同context；不跨context复用句柄，不在图仍存活时卸载binary。
Kernel GetKernel() {
    const char* path=std::getenv("COPY_SFA_MIRROR_AICPU_JSON");
    TORCH_CHECK(path && *path,"set COPY_SFA_MIRROR_AICPU_JSON to libcopy_sfa_mirror_aicpu.json");
    aclrtContext context=nullptr;
    TORCH_CHECK(aclrtGetCurrentContext(&context)==ACL_SUCCESS && context,"AICPU mirror needs a current NPU context");
    static std::mutex mutex;
    static std::map<std::pair<uintptr_t,std::string>,Kernel> kernels;
    std::lock_guard<std::mutex> lock(mutex);
    auto& kernel=kernels[{reinterpret_cast<uintptr_t>(context),path}];
    if (kernel.function) return kernel;
    char canonical[PATH_MAX];
    TORCH_CHECK(realpath(path,canonical),"AICPU mirror JSON path does not exist: ",path);
    aclrtBinaryLoadOption option{};
    option.type=ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
    option.value.cpuKernelMode=1; // 自定义同名.json/.so，不要求修改CANN/Hcomm内置包。
    aclrtBinaryLoadOptions options{}; options.numOpt=1; options.options=&option;
    auto result=aclrtBinaryLoadFromFile(canonical,&options,&kernel.binary);
    TORCH_CHECK(result==ACL_SUCCESS,"load AICPU mirror JSON/so failed: ",canonical," rc=",result);
    result=aclrtBinaryGetFunction(kernel.binary,"CopySfaMirrorAicpu",&kernel.function);
    if (result!=ACL_SUCCESS || !kernel.function) {
        aclrtBinaryUnLoad(kernel.binary); kernel={};
        TORCH_CHECK(false,"get CopySfaMirrorAicpu function failed: ",result);
    }
    return kernel;
}
void Launch(const Kernel& kernel,Args params,aclrtStream stream) {
    aclrtArgsHandle args=nullptr;
    auto result=aclrtKernelArgsInit(kernel.function,&args);
    TORCH_CHECK(result==ACL_SUCCESS,"AICPU mirror ArgsInit failed: ",result);
    aclrtParamHandle parameter=nullptr;
    result=aclrtKernelArgsAppend(args,&params,sizeof(params),&parameter);
    TORCH_CHECK(result==ACL_SUCCESS,"AICPU mirror ArgsAppend failed: ",result);
    result=aclrtKernelArgsFinalize(args);
    TORCH_CHECK(result==ACL_SUCCESS,"AICPU mirror ArgsFinalize failed: ",result);
    aclrtLaunchKernelAttr attr{}; attr.id=ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT; attr.value.timeout=30;
    aclrtLaunchKernelCfg cfg{}; cfg.numAttrs=1; cfg.attrs=&attr;
    result=aclrtLaunchKernelWithConfig(kernel.function,1,stream,&cfg,args,nullptr);
    TORCH_CHECK(result==ACL_SUCCESS,"launch CopySfaMirrorAicpu failed: ",result);
}
void Run(const at::Tensor& rows,const at::Tensor& generation,const at::Tensor& ticket,
    at::Tensor mirror,at::Tensor status,const c10::optional<at::Tensor>& copyStatus,
    bool profile,int64_t timeoutMs) {
    auto runtime=custom::GetCopySfaRuntime();
    const auto b=rows.numel(),groups=(b+15)/16;
    TORCH_CHECK(rows.dim()==1 && rows.scalar_type()==at::kInt && b>0 && b<=32,"AICPU mirror rows: INT32[B], B=1..32");
    TORCH_CHECK(generation.scalar_type()==at::kLong && generation.sizes()==at::IntArrayRef({groups}) &&
        ticket.scalar_type()==at::kLong && ticket.sizes()==at::IntArrayRef({groups,2}),"AICPU mirror generation/ticket shape mismatch");
    TORCH_CHECK(mirror.scalar_type()==at::kInt && mirror.dim()==2 && mirror.size(0)>=runtime->view.batch &&
        mirror.size(0)<=UINT32_MAX && mirror.size(1)>=runtime->view.sourceCapacity &&
        mirror.size(1)<=UINT32_MAX && mirror.size(1)%16==0,"AICPU mirror requires full contiguous padded INT32[R,W] rows");
    TORCH_CHECK(status.scalar_type()==at::kLong && status.sizes()==at::IntArrayRef({b,8}),"AICPU mirror index_status: INT64[B,8]");
    TORCH_CHECK(timeoutMs>0 && timeoutMs<=10000,"AICPU mirror timeout_ms must be 1..10000");
    nanovllm_dsa_a5_impl::CheckOneDeviceAndContiguous(rows,{&rows,&generation,&ticket,&mirror,&status},"AICPU mirror");
    TORCH_CHECK(rows.device().index()==runtime->device,"AICPU mirror runtime device mismatch");
    TORCH_CHECK(mirror.data_ptr()!=status.data_ptr() && reinterpret_cast<uintptr_t>(mirror.data_ptr())%64==0 &&
        reinterpret_cast<uintptr_t>(status.data_ptr())%64==0,"AICPU mirror/status need separate 64B aligned storage");
    const auto disjoint=[](const at::Tensor& a,const at::Tensor& b) {
        const auto x=reinterpret_cast<uintptr_t>(a.data_ptr()),y=reinterpret_cast<uintptr_t>(b.data_ptr());
        return x+a.numel()*a.element_size()<=y || y+b.numel()*b.element_size()<=x;
    };
    const at::Tensor* tensors[]={&rows,&generation,&ticket,&mirror,&status};
    for (uint32_t i=0;i<5;++i) for (uint32_t j=i+1;j<5;++j)
        TORCH_CHECK(disjoint(*tensors[i],*tensors[j]),"AICPU mirror arguments must not overlap");
    if (copyStatus) {
        TORCH_CHECK(copyStatus->scalar_type()==at::kLong && copyStatus->sizes()==at::IntArrayRef({b,4}),"copy_status: INT64[B,4]");
        nanovllm_dsa_a5_impl::CheckOneDeviceAndContiguous(rows,{&*copyStatus},"AICPU mirror copy_status");
        TORCH_CHECK(copyStatus->data_ptr()!=status.data_ptr() && copyStatus->data_ptr()!=mirror.data_ptr() &&
            reinterpret_cast<uintptr_t>(copyStatus->data_ptr())%32==0,"copy_status requires distinct 32B aligned storage");
        for (const auto* tensor:tensors)
            TORCH_CHECK(disjoint(*copyStatus,*tensor),"AICPU mirror copy_status must not overlap another argument");
    }
    Args args{kAbi,uint64_t(runtime->context.data_ptr()),uint64_t(rows.data_ptr()),uint64_t(generation.data_ptr()),
        uint64_t(ticket.data_ptr()),uint64_t(mirror.data_ptr()),uint64_t(status.data_ptr()),
        copyStatus ? uint64_t(copyStatus->data_ptr()):0,uint32_t(b),uint32_t(mirror.size(0)),
        uint32_t(mirror.size(1)),uint32_t(timeoutMs),uint32_t(profile),0};
    auto kernel=GetKernel(); // capture前用pybind load显式预加载；不在dequeue切换context。
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        auto use=GetUseStreamResFuncCoreNum(); TORCH_CHECK(use,"aclrtUseStreamResInCurrentThread unavailable"); use(stream);
    }
    auto keep=std::make_tuple(runtime,rows,generation,ticket,mirror,status,copyStatus);
    auto call=[kernel,args,stream,keep]() -> int {
        (void)keep;
        if (c10_npu::check_dequeue_need_use(stream)) {
            auto use=GetUseStreamResFuncCoreNum(); TORCH_CHECK(use,"aclrtUseStreamResInCurrentThread unavailable"); use(stream);
        }
        Launch(kernel,args,stream); return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("CopySfaMirrorAicpu",call);
}
void Meta(const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor,at::Tensor,
    const c10::optional<at::Tensor>&,bool,int64_t) {}
} // namespace

TORCH_LIBRARY_FRAGMENT(nanovllm_dsa,m) {
    m.def("remote_du_mirror_aicpu_out(Tensor req_pool_entries, Tensor generation, Tensor ordering_ticket, "
        "Tensor(a!) mirror, Tensor(b!) index_status, Tensor(c!)? copy_status=None, bool profile=False, int timeout_ms=5000) -> ()");
}
TORCH_LIBRARY_IMPL(nanovllm_dsa,PrivateUse1,m) { m.impl("remote_du_mirror_aicpu_out",&Run); }
TORCH_LIBRARY_IMPL(nanovllm_dsa,Meta,m) { m.impl("remote_du_mirror_aicpu_out",&Meta); }
#endif

namespace custom {
void BindMirrorAicpu(pybind11::module& m) {
    m.def("remote_du_mirror_aicpu_available",[]() { return bool(ENABLE_MIRROR_AICPU); });
#if ENABLE_MIRROR_AICPU
    m.def("remote_du_mirror_aicpu_load",[]() { (void)GetKernel(); });
#endif
}
} // namespace custom
