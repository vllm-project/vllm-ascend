// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../aiv_urma/remote_du_protocol.h"
#include <fstream>
#include <vector>
#include <stdexcept>
namespace remote_du {
// 仅离线 fixture，不是 wire 协议。采集运行含文件 IO，不作为性能结果。
constexpr uint64_t kCaptureMagic=0x4455434150543033ULL;
struct CaptureFrame {
    Request request{};
    std::vector<Descriptor> descriptors;
    std::vector<int32_t> topk;
    Response response{};
    std::vector<Install> records;
};
template<class T> inline void CaptureWrite(std::ostream& out,const T* data,size_t count=1) {
    out.write(reinterpret_cast<const char*>(data),sizeof(T)*count);
    if (!out) throw std::runtime_error("DU capture write failed");
}
template<class T> inline void CaptureRead(std::istream& in,T* data,size_t count=1) {
    in.read(reinterpret_cast<char*>(data),sizeof(T)*count);
    if (!in) throw std::runtime_error("DU capture truncated");
}
inline void WriteFrame(std::ostream& out,const CaptureFrame& f) {
    CaptureWrite(out,&f.request); CaptureWrite(out,f.descriptors.data(),f.descriptors.size());
    CaptureWrite(out,f.topk.data(),f.topk.size()); CaptureWrite(out,&f.response);
    CaptureWrite(out,f.records.data(),f.records.size()); out.flush();
}
inline CaptureFrame ReadFrame(std::istream& in) {
    CaptureFrame f; CaptureRead(in,&f.request);
    if (f.request.version!=kVersion) throw std::runtime_error("DU capture requires protocol v3");
    if (!f.request.batch || f.request.batch>kMaxGroup) throw std::runtime_error("bad capture batch");
    f.descriptors.resize(f.request.batch); f.topk.resize(f.request.batch*4*2048);
    CaptureRead(in,f.descriptors.data(),f.descriptors.size()); CaptureRead(in,f.topk.data(),f.topk.size());
    CaptureRead(in,&f.response);
    if (f.response.version!=kVersion || f.response.status || f.response.missCount>kMaxMisses) throw std::runtime_error("bad capture response");
    f.records.resize(f.response.missCount); CaptureRead(in,f.records.data(),f.records.size()); return f;
}
} // namespace remote_du
