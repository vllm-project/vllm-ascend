// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cstring>
#include "../../host_offload/remote_store_control.h"
namespace custom {
namespace {
void Column(const at::Tensor& t,at::ScalarType dtype,const char* name) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type()==dtype && t.dim()==1 && t.is_contiguous(),
        name," must be a contiguous CPU column");
}
template<class Out,class In> std::vector<Out> Values(const at::Tensor& t) {
    std::vector<Out> values(t.numel()); const auto* data=t.data_ptr<In>();
    for(int64_t i=0;i<t.numel();++i) { TORCH_CHECK(data[i]>=0,"negative control field"); values[i]=data[i]; }
    return values;
}
}
void BindRemoteStore(pybind11::module& m) {
    namespace py=pybind11;
    py::class_<remote_store::Client>(m,"RemoteKvStoreClient")
        .def(py::init<std::string,uint64_t>(),py::arg("endpoint"),py::arg("expected_store_id")=0)
        .def_property_readonly("store_id",&remote_store::Client::id)
        .def_property_readonly("features",&remote_store::Client::features)
        .def_property_readonly("layout",[](remote_store::Client& c) {
            auto l=c.layout(); return py::make_tuple(l.layers,l.requests,l.capacity,128,656);
        })
        .def("create_requests",[](remote_store::Client& c,const at::Tensor& keys,const at::Tensor& capacities) {
            Column(capacities,at::kInt,"capacities");
            TORCH_CHECK(keys.device().is_cpu() && keys.scalar_type()==at::kLong && keys.is_contiguous() &&
                keys.dim()==2 && keys.size(1)==2 && keys.size(0)==capacities.numel(),"keys must be CPU int64 [N,2]");
            auto result=at::empty({keys.size(0)},at::TensorOptions().dtype(at::kLong).device(at::kCPU));
            const auto* ids=keys.data_ptr<int64_t>(); const auto* caps=capacities.data_ptr<int32_t>();
            py::gil_scoped_release release;
            for(int64_t i=0;i<keys.size(0);++i) {
                TORCH_CHECK(ids[i*2]>=0 && ids[i*2+1]>=0 && caps[i]>0,"invalid CREATE fields");
                result.data_ptr<int64_t>()[i]=c.Create(ids[i*2],ids[i*2+1],caps[i]);
            }
            return result;
        })
        .def("put_packed_pages",[](remote_store::Client& c,uint32_t layer,const at::Tensor& handles,
            const at::Tensor& pages,const at::Tensor& data) {
            Column(handles,at::kLong,"handles"); Column(pages,at::kInt,"pages");
            TORCH_CHECK(handles.numel()==pages.numel() && data.device().is_cpu() && data.scalar_type()==at::kByte &&
                data.is_contiguous() && data.dim()==3 && data.size(0)==handles.numel() && data.size(1)==128 &&
                data.size(2)==656,"PUT expects CPU uint8 [N,128,656] raw bytes");
            auto h=Values<uint64_t,int64_t>(handles); auto p=Values<uint32_t,int32_t>(pages);
            py::gil_scoped_release release;
            // 控制面分包，不改 KV page 粒度；同步返回后允许复用 data。
            for(size_t start=0;start<h.size();start+=remote_store::kMaxPutPages) {
                const auto end=std::min(h.size(),start+remote_store::kMaxPutPages);
                c.Put(layer,{h.begin()+start,h.begin()+end},{p.begin()+start,p.begin()+end},
                    data.data_ptr<uint8_t>()+start*remote_store::kPageBytes,(end-start)*remote_store::kPageBytes);
            }
        })
        .def("wait_put_done",[](remote_store::Client& c,const at::Tensor& handles,const at::Tensor& pages,uint32_t timeout) {
            Column(handles,at::kLong,"handles"); Column(pages,at::kInt,"target_pages");
            auto h=Values<uint64_t,int64_t>(handles); auto p=Values<uint32_t,int32_t>(pages);
            std::vector<remote_store::Done> done;
            { py::gil_scoped_release release; done=c.Wait(h,p,timeout); }
            auto versions=at::empty_like(handles),counts=at::empty_like(pages);
            for(size_t i=0;i<done.size();++i) { versions.data_ptr<int64_t>()[i]=done[i].version; counts.data_ptr<int32_t>()[i]=done[i].pages; }
            return py::make_tuple(handles.clone(),versions,counts);
        },py::arg("handles"),py::arg("target_pages"),py::arg("timeout_ms")=30000)
        .def("current_done",[](remote_store::Client& c,const at::Tensor& handles) {
            Column(handles,at::kLong,"handles"); auto h=Values<uint64_t,int64_t>(handles);
            std::vector<remote_store::Done> done;
            { py::gil_scoped_release release; done=c.CurrentDone(h); }
            auto versions=at::zeros_like(handles);
            auto counts=at::zeros(handles.sizes(),handles.options().dtype(at::kInt));
            for(size_t i=0;i<done.size();++i) {
                versions.data_ptr<int64_t>()[i]=done[i].version; counts.data_ptr<int32_t>()[i]=done[i].pages;
            }
            return py::make_tuple(handles.clone(),versions,counts);
        })
        .def("close_requests",[](remote_store::Client& c,const at::Tensor& handles) {
            Column(handles,at::kLong,"handles"); auto h=Values<uint64_t,int64_t>(handles);
            py::gil_scoped_release release; c.Close(h);
        })
        .def("debug_read_pages",[](remote_store::Client& c,uint64_t handle,uint32_t layer,
            uint32_t first,uint32_t count,uint64_t version) {
            remote_store::DebugPages result;
            { py::gil_scoped_release release; result=c.DebugRead(handle,layer,first,count,version); }
            auto raw=at::empty({int64_t(count),128,656},at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            std::memcpy(raw.data_ptr(),result.bytes.data(),result.bytes.size());
            py::dict meta;
            meta["store_id"]=c.id(); meta["request_handle"]=handle; meta["version"]=result.done.version;
            meta["done_pages"]=result.done.pages; meta["closed"]=result.closed; meta["layer"]=layer;
            meta["page_start"]=first; meta["page_count"]=count; meta["page_tokens"]=128; meta["token_bytes"]=656;
            return py::make_tuple(meta,raw);
        },py::arg("request_handle"),py::arg("layer_id"),py::arg("page_start"),py::arg("page_count"),py::arg("version")=0);
}
}
