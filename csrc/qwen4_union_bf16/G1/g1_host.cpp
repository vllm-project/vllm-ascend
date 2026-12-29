// SPDX-License-Identifier: Apache-2.0
#include <ATen/core/Tensor.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <dlfcn.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace {
using Load=int32_t(*)(const char*,void*,void**);using Get=int32_t(*)(void*,const char*,void**);using Launch=int32_t(*)(void*,uint32_t,void*,void*,void*,size_t,void*,size_t);using Control=int32_t(*)(uint64_t*,uint32_t*);
struct Kernel{std::string splitPath,mergePath;int64_t device;void *splitBinary=nullptr,*mergeBinary=nullptr,*split=nullptr,*merge=nullptr;uint64_t control=0;Launch launch=nullptr;};
std::mutex mutex;std::vector<std::shared_ptr<Kernel>> kernels;
int64_t loadKernel(const std::string& splitPath,const std::string& mergePath,int64_t device){
 TORCH_CHECK(device>=0&&device<128,"invalid device");c10::DeviceGuard guard(c10::Device(c10::DeviceType::PrivateUse1,static_cast<c10::DeviceIndex>(device)));std::lock_guard<std::mutex> lock(mutex);
 for(size_t i=0;i<kernels.size();++i)if(kernels[i]->device==device&&kernels[i]->splitPath==splitPath&&kernels[i]->mergePath==mergePath)return i;
 void* acl=dlopen("libascendcl.so",RTLD_NOW|RTLD_LOCAL);void* runtime=dlopen("libruntime.so",RTLD_NOW|RTLD_LOCAL);TORCH_CHECK(acl&&runtime,"CANN unavailable");
 auto load=(Load)dlsym(acl,"aclrtBinaryLoadFromFile");auto get=(Get)dlsym(acl,"aclrtBinaryGetFunction");auto control=(Control)dlsym(runtime,"rtGetC2cCtrlAddr");auto k=std::make_shared<Kernel>();k->launch=(Launch)dlsym(acl,"aclrtLaunchKernelWithHostArgs");TORCH_CHECK(load&&get&&control&&k->launch,"native ABI unavailable");
 k->splitPath=splitPath;k->mergePath=mergePath;k->device=device;
 TORCH_CHECK(load(splitPath.c_str(),nullptr,&k->splitBinary)==0&&get(k->splitBinary,"qwen4_g1_split_attention_r1",&k->split)==0,"split load failed");
 TORCH_CHECK(load(mergePath.c_str(),nullptr,&k->mergeBinary)==0&&get(k->mergeBinary,"qwen4_g1_merge_attention_r1",&k->merge)==0,"merge load failed");uint32_t length=0;TORCH_CHECK(control(&k->control,&length)==0&&k->control,"C2C control unavailable");kernels.push_back(k);return kernels.size()-1;
}
struct SplitArgs{void *q,*cache,*groups,*masks,*counts,*scores,*probability,*contribution,*partials;uint32_t heads,pages,splits,reserved;uint64_t pageStride,qRowStride,qHeadStride,control;};static_assert(sizeof(SplitArgs)==120);
struct MergeArgs{void *partials,*output;uint32_t heads,splits;uint64_t outputHeadStride;};static_assert(sizeof(MergeArgs)==32);
uint64_t footprint(const at::Tensor&t){uint64_t n=1;for(int64_t d=0;d<t.dim();++d){TORCH_CHECK(t.stride(d)>=0,"negative stride");n+=(t.size(d)-1)*t.stride(d);}return n*t.element_size();}
void launchNative(const at::Tensor&q,const at::Tensor&cache,const at::Tensor&groups,const at::Tensor&masks,const at::Tensor&counts,const at::Tensor&scores,const at::Tensor&probability,const at::Tensor&contribution,const at::Tensor&partials,const at::Tensor&output,int64_t splits,int64_t handle){
 TORCH_CHECK(q.device().type()==c10::DeviceType::PrivateUse1,"NPU required");c10::DeviceGuard guard(q.device());
 TORCH_CHECK(q.dim()==3&&q.size(0)==1&&q.size(1)>=1&&q.size(1)<=4&&q.size(2)==256&&q.stride(2)==1&&q.stride(1)>=256&&q.stride(1)%16==0&&q.storage_offset()%16==0,"Q contract [1,1..4,256] BF16 aligned head stride");
 TORCH_CHECK(cache.dim()==5&&cache.size(0)>0&&cache.size(0)<=(1<<18)&&cache.size(1)==1&&cache.size(2)==16&&cache.size(3)==128&&cache.size(4)==16,"KKVV shape");
 TORCH_CHECK(cache.stride(0)>=65536&&cache.stride(0)%16==0&&cache.stride(1)==65536&&cache.stride(2)==2048&&cache.stride(3)==16&&cache.stride(4)==1&&cache.storage_offset()%16==0,"KKVV stride");
 const uint64_t cacheElements=(cache.size(0)-1)*cache.stride(0)+65536;TORCH_CHECK((cache.storage_offset()+cacheElements)*2<=cache.storage().nbytes(),"KKVV V/padding storage bounds");
 TORCH_CHECK(splits>=1&&splits<=24,"splits1..24 on qualified A3 MIX1:2 mode");
 TORCH_CHECK(groups.scalar_type()==at::kInt&&masks.scalar_type()==at::kInt&&counts.scalar_type()==at::kInt&&groups.numel()==4096&&masks.numel()==4096&&counts.numel()==1,"physical/mask/count contract");
 TORCH_CHECK(output.sizes()==q.sizes()&&output.stride(2)==1&&output.stride(1)>=256&&output.stride(1)%16==0&&output.storage_offset()%16==0,"output stride/shape");
 TORCH_CHECK(q.scalar_type()==at::kBFloat16&&cache.scalar_type()==at::kBFloat16&&probability.scalar_type()==at::kBFloat16&&output.scalar_type()==at::kBFloat16,"BF16 required");
 TORCH_CHECK(scores.scalar_type()==at::kFloat&&contribution.scalar_type()==at::kFloat&&partials.scalar_type()==at::kFloat,"FP32 scratch required");
 TORCH_CHECK(scores.numel()>=splits*3*16*128&&probability.numel()>=splits*3*16*128&&contribution.numel()>=splits*3*16*256&&partials.numel()>=splits*4*264,"scratch capacity");
 std::vector<at::Tensor> inputs{q,cache,groups,masks,counts},writes{scores,probability,contribution,partials,output};
 std::vector<at::Tensor> retained{q,cache,groups,masks,counts,scores,probability,contribution,partials,output};for(const auto&t:retained)TORCH_CHECK(t.device()==q.device(),"same device");
 for(const auto&t:{groups,masks,counts,scores,probability,contribution,partials})TORCH_CHECK(t.is_contiguous(),"metadata/scratch contiguous");
 auto overlap=[&](const at::Tensor&a,const at::Tensor&b){auto aa=(uintptr_t)a.data_ptr(),bb=(uintptr_t)b.data_ptr();auto an=footprint(a),bn=b.is_same(cache)?cacheElements*2:footprint(b);return aa<bb+bn&&bb<aa+an;};
 for(size_t i=0;i<writes.size();++i){for(const auto&t:inputs)TORCH_CHECK(!overlap(writes[i],t),"write/input alias");for(size_t j=0;j<i;++j)TORCH_CHECK(!overlap(writes[i],writes[j]),"write/write alias");}
 std::shared_ptr<Kernel> k;{std::lock_guard<std::mutex> lock(mutex);TORCH_CHECK(handle>=0&&size_t(handle)<kernels.size(),"not loaded");k=kernels[handle];}TORCH_CHECK(k->device==q.device().index(),"handle device mismatch");
 auto stream=c10_npu::getCurrentNPUStream();for(const auto&t:retained)c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(),stream);
 SplitArgs sa{q.data_ptr(),cache.data_ptr(),groups.data_ptr(),masks.data_ptr(),counts.data_ptr(),scores.data_ptr(),probability.data_ptr(),contribution.data_ptr(),partials.data_ptr(),uint32_t(q.size(1)),uint32_t(cache.size(0)),uint32_t(splits),0,uint64_t(cache.stride(0)),uint64_t(q.stride(0)),uint64_t(q.stride(1)),k->control};
 MergeArgs ma{partials.data_ptr(),output.data_ptr(),uint32_t(q.size(1)),uint32_t(splits),uint64_t(output.stride(1))};void* nativeStream=stream.stream(false);
 at_npu::native::OpCommand::RunOpApiV2("Qwen4G1AttentionSplitMergeR1",[k,nativeStream,sa,ma,retained=std::move(retained)]()mutable->int{int rc=k->launch(k->split,sa.splits,nativeStream,nullptr,&sa,sizeof(sa),nullptr,0);if(rc)return rc;return k->launch(k->merge,(ma.heads+1)/2,nativeStream,nullptr,&ma,sizeof(ma),nullptr,0);},false);
}
void meta(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,int64_t,int64_t){}
}
TORCH_LIBRARY(qwen4_g1_attention_r1_private,m){m.def("load(str split,str merge,int device)->int",TORCH_FN(loadKernel));m.def("launch(Tensor q,Tensor cache,Tensor groups,Tensor masks,Tensor counts,Tensor(a!) scores,Tensor(b!) probability,Tensor(c!) contribution,Tensor(d!) partials,Tensor(e!) output,int splits,int handle)->()");}
TORCH_LIBRARY_IMPL(qwen4_g1_attention_r1_private,PrivateUse1,m){m.impl("launch",TORCH_FN(launchNative));}
TORCH_LIBRARY_IMPL(qwen4_g1_attention_r1_private,Meta,m){m.impl("launch",TORCH_FN(meta));}
