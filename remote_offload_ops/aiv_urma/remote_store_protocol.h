// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace remote_store {
constexpr uint32_t kControlMagic=0x504b5631, kControlVersion=1;
constexpr uint32_t kMaxPutPages=256;
constexpr uint64_t kPutCpuBytes=1ULL<<0, kPackedC8_656=1ULL<<4;
constexpr uint64_t kDebugReadPages=1ULL<<5;
constexpr uint64_t kDirectPut=1ULL<<6;
constexpr uint32_t kMaxDirectPutPages=4096;
constexpr uint64_t kStoreFeatures=kPutCpuBytes|kPackedC8_656|kDebugReadPages|kDirectPut;
constexpr uint64_t kMaxControlBytes=64ULL*1024*1024;
enum class Op : uint32_t { Open=1,Create,Put,Wait,Snapshot,Lease,Close,DebugRead,ReservePut,CompletePut,Backing,CurrentDone };
// 不序列化 C++ 结构布局；所有整数固定宽度、小端。响应 status!=0 时 body 为错误文本。
struct Writer {
    std::vector<uint8_t> bytes;
    void U32(uint32_t n) { for (unsigned i=0;i<4;++i) bytes.push_back(uint8_t(n>>(i*8))); }
    void U64(uint64_t n) { for (unsigned i=0;i<8;++i) bytes.push_back(uint8_t(n>>(i*8))); }
    void Raw(const void* data,size_t n) {
        if (!n) return;
        const auto* p=static_cast<const uint8_t*>(data); bytes.insert(bytes.end(),p,p+n);
    }
    void Text(const std::string& s) { U32(uint32_t(s.size())); Raw(s.data(),s.size()); }
};
struct Reader {
    const uint8_t* data; size_t size,pos=0;
    explicit Reader(const std::vector<uint8_t>& b):data(b.data()),size(b.size()) {}
    const uint8_t* Raw(size_t n) {
        if (n>size-pos) throw std::invalid_argument("truncated Store message");
        auto* p=data+pos; pos+=n; return p;
    }
    uint32_t U32() { auto* p=Raw(4); uint32_t n=0; for(unsigned i=0;i<4;++i) n|=uint32_t(p[i])<<(i*8); return n; }
    uint64_t U64() { auto* p=Raw(8); uint64_t n=0; for(unsigned i=0;i<8;++i) n|=uint64_t(p[i])<<(i*8); return n; }
    std::string Text() { const auto n=U32(); auto* p=Raw(n); return std::string(reinterpret_cast<const char*>(p),n); }
    void End() { if (pos!=size) throw std::invalid_argument("trailing Store message bytes"); }
};
} // namespace remote_store
