// SPDX-License-Identifier: Apache-2.0
#include "c8_ops_common.h"
#include "copy_sfa_runtime.h"
#include "../../aiv_urma/remote_du_protocol.h"
#include <tuple>
#include <mutex>
#include <cstring>
#include <cstdio>
#include <vector>

namespace {
std::shared_ptr<custom::CopySfaFixture> mock;
std::mutex mockMutex;

void Run(const at::Tensor& query,at::Tensor packed,const at::Tensor& prepared,const at::Tensor& table,
    const at::Tensor& actualQ,const at::Tensor& rows,const at::Tensor& generation,at::Tensor ticket,
    at::Tensor mirror,double scale,at::Tensor out,at::Tensor maximum,at::Tensor sum,at::Tensor status,
    bool updateMirror,bool residentInput) {
    auto r=custom::GetCopySfaRuntime();
    TORCH_CHECK(r->residentInput==residentInput,"resident_input must match copy_sfa_mock_create");
    const int64_t b=actualQ.numel(),g=(b+15)/16;
    TORCH_CHECK(b>0 && b<=32,"CopySFA graph capacity must be 1..32; device validates active rows");
    TORCH_CHECK(query.scalar_type()==at::kBFloat16 && query.dim()==3 && query.size(0)==4*b &&
        (query.size(1)==32 || query.size(1)==64) && query.size(2)==576,
        "CopySFA requires BF16 query [4B,H,576], H=32/64");
    TORCH_CHECK(packed.scalar_type()==at::ScalarType::Float8_e4m3fn && packed.dim()==4 &&
        packed.size(1)==128 && packed.size(2)==1 && packed.size(3)==656,
        "CopySFA packed KV must be FP8 storage [P,128,1,656]");
    const auto check=[](const at::Tensor& t,at::ScalarType type,at::IntArrayRef shape) {
        TORCH_CHECK(t.scalar_type()==type && t.sizes()==shape,"CopySFA invalid dtype/shape: ",t.sizes());
    };
    TORCH_CHECK(prepared.dim()==3 && (prepared.size(2)==2304 || prepared.size(2)==2308),
        "prepared slots: framework=2304, legacy fixture=2308");
    check(prepared,at::kInt,{4*b,1,prepared.size(2)}); check(actualQ,at::kInt,{b}); check(rows,at::kInt,{b});
    check(generation,at::kLong,{g}); check(ticket,at::kLong,{g,2});
    TORCH_CHECK(mirror.scalar_type()==at::kInt && mirror.dim()==2 &&
        mirror.size(0)>=r->view.batch && mirror.size(1)>=r->view.sourceCapacity &&
        mirror.size(1)<=UINT32_MAX && mirror.size(1)%16==0,
        "CopySFA mirror must be int32 [R>=requests,W>=capacity], 64B-aligned rows; pass the full padded view");
    check(out,at::kBFloat16,{4*b,query.size(1),512}); check(maximum,at::kFloat,{1}); check(sum,at::kFloat,{1});
    check(status,at::kLong,{b,4});
    TORCH_CHECK(table.scalar_type()==at::kInt && table.dim()==2 && table.size(0)==b &&
        table.size(1)*128>=r->view.slots+(prepared.size(2)==2308?260:256),"CopySFA block table too small");
    nanovllm_dsa_a5_impl::CheckOneDeviceAndContiguous(query,
        {&query,&packed,&prepared,&table,&actualQ,&rows,&generation,&ticket,&mirror,&out,&maximum,&sum,&status},"CopySFA");
    TORCH_CHECK(query.device().index()==r->device,"CopySFA runtime device mismatch");
    int64_t context=reinterpret_cast<int64_t>(r->context.data_ptr());
    int64_t profile=r->profile.defined() ? reinterpret_cast<int64_t>(r->profile.data_ptr()) : 0;
    auto keep=std::make_tuple(r,query,packed,prepared,table,actualQ,rows,generation,ticket,mirror,out,maximum,sum,status);
    EXEC_NPU_CMD_ORDERED(aclnnA5CopySfaMtpC8,keep,query,packed,prepared,table,actualQ,rows,generation,ticket,mirror,
        scale,context,profile,updateMirror,residentInput,packed,mirror,ticket,out,maximum,sum,status);
}
void Meta(const at::Tensor&,at::Tensor,const at::Tensor&,const at::Tensor&,const at::Tensor&,
    const at::Tensor&,const at::Tensor&,at::Tensor,at::Tensor,double,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool,bool) {}
void H2D(void* dest,const void* src,size_t bytes) {
    TORCH_CHECK(aclrtMemcpy(dest,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE)==0,"CopySFA fixture H2D failed");
}
}
namespace custom {
std::shared_ptr<const CopySfaFixture> GetCopySfaRuntime() {
    std::lock_guard<std::mutex> lock(mockMutex);
    TORCH_CHECK(mock,"call copy_sfa_mock_create first");
    return mock;
}
void BindCopySfaRuntime(pybind11::module& m) {
    BindMirrorAicpu(m);
    m.def("copy_sfa_resident_input_version",[]() { return 1; });
    m.def("copy_sfa_profile",[]() {
        auto r=GetCopySfaRuntime();
        TORCH_CHECK(r->profile.defined(),"enable profile when creating the CopySFA fixture");
        TORCH_CHECK(aclrtSynchronizeDevice()==0,"CopySFA profile synchronize failed");
        auto out=at::empty({int64_t(r->view.layers),int64_t(r->view.batch),4,2,copy_sfa::kProfileWords},at::TensorOptions().dtype(at::kLong));
        TORCH_CHECK(aclrtMemcpy(out.data_ptr(),out.numel()*8,r->profile.data_ptr(),
            out.numel()*8,ACL_MEMCPY_DEVICE_TO_HOST)==0,"CopySFA profile D2H failed");
        return out;
    });
    m.def("copy_sfa_mock_create",[](const at::Tensor& owners,int64_t capacity,const std::string& device,bool profile,bool residentInput) {
        std::lock_guard<std::mutex> lock(mockMutex);
        TORCH_CHECK(!mock,"close previous CopySFA mock first");
        TORCH_CHECK(owners.device().is_cpu() && owners.scalar_type()==at::kInt && owners.dim()==3 && owners.is_contiguous(),
            "owners must be CPU int32 [L,B,S]");
        TORCH_CHECK(device.rfind("npu:",0)==0,"use npu:<index>");
        auto c=std::make_shared<CopySfaFixture>(); c->device=std::stoi(device.substr(4));
        c->residentInput=residentInput;
        auto options=at::TensorOptions().device(c10::Device(c10::DeviceType::PrivateUse1,c->device)).dtype(at::kByte);
        auto& context=c->view;
        context.layers=owners.size(0); context.batch=owners.size(1);
        context.slots=owners.size(2); context.sourceCapacity=capacity;
        c->context=at::empty({int64_t(sizeof(context))},options);
        c->replies=at::zeros({int64_t(kRawUbCommandSlots*remote_du::kReplyStride)},options);
        c->completions=at::zeros({int64_t(kRawUbCommandSlots*kRawUbCompletionStride)},options);
        if (profile) c->profile=at::zeros({int64_t(context.layers)*context.batch*8*copy_sfa::kProfileWords},options.dtype(at::kLong));
        const uint64_t groups=(context.batch+remote_du::kMaxGroup-1)/remote_du::kMaxGroup;
        context.period=((context.layers*groups+kRawUbCommandSlots-1)/kRawUbCommandSlots)*kRawUbCommandSlots;
        context.replies=reinterpret_cast<uint64_t>(c->replies.data_ptr());
        context.completions=reinterpret_cast<uint64_t>(c->completions.data_ptr());
        TORCH_CHECK(aclrtSynchronizeDevice()==0,"mock initialize synchronize failed");
        H2D(c->context.data_ptr(),&context,sizeof(context)); mock=c;
        std::printf("COPY_SFA_MOCK_BUFFERS context=0x%llx reply=0x%llx completion=0x%llx stride=%llu slots=%u registered=0 resident_input=%u\n",
            (unsigned long long)c->context.data_ptr(),(unsigned long long)context.replies,
            (unsigned long long)context.completions,(unsigned long long)remote_du::kReplyStride,
            unsigned(kRawUbCommandSlots),unsigned(residentInput));
        std::fflush(stdout);
    },pybind11::arg("owners"),pybind11::arg("capacity"),pybind11::arg("device"),pybind11::arg("profile")=false,
        pybind11::arg("resident_input")=false);
    m.def("copy_sfa_mock_seed",[](int64_t gen,const at::Tensor& offsets,const at::Tensor& records,
        const at::Tensor& payload,const at::Tensor& queryOffsets,const at::Tensor& routes,bool ready,int64_t error) {
        TORCH_CHECK(mock && gen>0,"create CopySFA mock first");
        TORCH_CHECK(offsets.device().is_cpu() && offsets.scalar_type()==at::kInt && offsets.is_contiguous() && offsets.numel()<=17 &&
            records.device().is_cpu() && records.scalar_type()==at::kInt && records.is_contiguous() &&
            records.dim()==2 && records.size(1)==remote_du::kInstallWords && records.size(0)<=remote_du::kMaxMisses &&
            payload.device().is_cpu() && payload.scalar_type()==at::kByte && payload.is_contiguous() &&
            payload.numel()==records.size(0)*656 && offsets.numel()>=2 &&
            queryOffsets.device().is_cpu() && queryOffsets.scalar_type()==at::kInt && queryOffsets.is_contiguous() &&
            queryOffsets.dim()==2 && queryOffsets.size(0)==offsets.numel()-1 && queryOffsets.size(1)==5 &&
            routes.device().is_cpu() && routes.scalar_type()==at::kInt && routes.is_contiguous() &&
            routes.dim()==1 && routes.numel()<=remote_du::kMaxRoutes,"invalid mock response v3");
        std::vector<uint32_t> slotRoutes;
        if(mock->residentInput) {
            slotRoutes.resize(routes.numel());
            const auto* off=offsets.data_ptr<int32_t>();
            const auto* rec=records.data_ptr<int32_t>();
            const auto* bounds=queryOffsets.data_ptr<int32_t>();
            const auto* input=routes.data_ptr<int32_t>();
            TORCH_CHECK(off[0]==0 && off[offsets.numel()-1]==records.size(0),"invalid resident record offsets");
            int32_t cursor=0;
            for(int64_t b=0;b<offsets.numel()-1;++b) {
                TORCH_CHECK(off[b]>=0 && off[b+1]>=off[b] && off[b+1]<=records.size(0),"invalid resident record range");
                TORCH_CHECK(bounds[b*5]==cursor,"resident routes must be contiguous per request");
                for(unsigned q=0;q<4;++q) {
                    const auto first=bounds[b*5+q],last=bounds[b*5+q+1];
                    TORCH_CHECK(first>=0 && last>=first && last<=routes.numel(),"invalid resident query routes");
                    for(int32_t i=first;i<last;++i) {
                        const auto ordinal=uint32_t(input[i])&~remote_du::kInstallBit;
                        TORCH_CHECK(ordinal<uint32_t(off[b+1]-off[b]),"resident ordinal outside request");
                        const auto slot=rec[(uint64_t(off[b])+ordinal)*remote_du::kInstallWords+1];
                        TORCH_CHECK(slot>=0 && uint32_t(slot)<mock->view.slots,"resident slot outside budget");
                        slotRoutes[i]=uint32_t(slot);
                    }
                }
                cursor=bounds[b*5+4];
            }
            TORCH_CHECK(cursor==routes.numel(),"unassigned resident routes");
        }
        TORCH_CHECK(aclrtSynchronizeDevice()==0,"mock seed synchronize failed");
        auto* reply=mock->replies.data_ptr<uint8_t>()+((gen-1)%kRawUbCommandSlots)*remote_du::kReplyStride;
        remote_du::Response h{}; h.generation=gen; h.status=error; h.missCount=records.size(0);
        h.version=remote_du::kVersion; h.routeCount=routes.numel();
        h.routesOffset=remote_du::Align64(remote_du::kRecordsOffset+uint64_t(h.missCount)*sizeof(remote_du::Install));
        h.metadataBytes=remote_du::Align64(h.routesOffset+uint64_t(h.routeCount)*4);
        H2D(reply,&h,sizeof(h)); H2D(reply+remote_du::kOffsetsOffset,offsets.data_ptr(),offsets.numel()*4);
        H2D(reply+remote_du::kPlanOffsetsOffset,queryOffsets.data_ptr(),queryOffsets.numel()*4);
        if (routes.numel()) H2D(reply+h.routesOffset,
            mock->residentInput ? static_cast<const void*>(slotRoutes.data()):routes.data_ptr(),routes.numel()*4);
        if (records.numel()) {
            H2D(reply+remote_du::kRecordsOffset,records.data_ptr(),records.numel()*4);
            H2D(reply+remote_du::kPayloadOffset,payload.data_ptr(),payload.numel());
        }
        uint64_t value=ready?uint64_t(gen):0;
        H2D(mock->completions.data_ptr<uint8_t>()+((gen-1)%kRawUbCommandSlots)*kRawUbCompletionStride,&value,8);
    },pybind11::arg("generation"),pybind11::arg("offsets"),pybind11::arg("records"),pybind11::arg("payload"),
        pybind11::arg("query_offsets"),pybind11::arg("routes"),
        pybind11::arg("ready")=true,pybind11::arg("error")=0);
    m.def("copy_sfa_mock_publish",[](int64_t gen) {
        TORCH_CHECK(mock && gen>0,"create CopySFA mock first");
        auto src=at::full({1},gen,at::TensorOptions().dtype(at::kLong).pinned_memory(true));
        auto stream=c10_npu::getCurrentNPUStream().stream(false);
        TORCH_CHECK(aclrtMemcpyAsync(mock->completions.data_ptr<uint8_t>()+
            ((gen-1)%kRawUbCommandSlots)*kRawUbCompletionStride,8,src.data_ptr(),8,
            ACL_MEMCPY_HOST_TO_DEVICE,stream)==0,"mock async publication failed");
        mock->publication.push_back(src);
    });
    m.def("copy_sfa_mock_close",[]() {
        TORCH_CHECK(aclrtSynchronizeDevice()==0,"mock close synchronize failed");
        std::lock_guard<std::mutex> lock(mockMutex); mock.reset();
    });
}
}
TORCH_LIBRARY_FRAGMENT(nanovllm_dsa,m) {
    m.def("copy_sfa_mtp_c8_out(Tensor query, Tensor(a!) packed_kv, Tensor prepared_slots, Tensor block_table, "
        "Tensor actual_q, Tensor req_pool_entries, Tensor generation, Tensor(b!) ordering_ticket, Tensor(c!) mirror, "
        "float scale, Tensor(d!) attention_out, Tensor(e!) softmax_max, Tensor(f!) softmax_sum, Tensor(g!) status, "
        "bool update_mirror=True, bool resident_input=False) -> ()");
}
TORCH_LIBRARY_IMPL(nanovllm_dsa,PrivateUse1,m) { m.impl("copy_sfa_mtp_c8_out",&Run); }
TORCH_LIBRARY_IMPL(nanovllm_dsa,Meta,m) { m.impl("copy_sfa_mtp_c8_out",&Meta); }
