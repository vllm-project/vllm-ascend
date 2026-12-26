// SPDX-License-Identifier: Apache-2.0
#include "remote_store_binding.h"
#include <cstdio>
#include <stdexcept>
namespace remote_store {
namespace {
struct Lifetime {
    Client client;
    std::vector<Done> leases;
    Lifetime(const std::string& endpoint,uint64_t store,std::shared_ptr<Store> local)
        :client(endpoint,store,std::move(local)) {}
    ~Lifetime() {
        for(const auto& d:leases) try { client.Lease(d.handle,d.version,-1); }
        catch(const std::exception& e) { std::fprintf(stderr,"STORE_UNBIND_FAILED handle=%llu %s\n",
            static_cast<unsigned long long>(d.handle),e.what()); }
    }
};
}
std::shared_ptr<remote_du::PageSource> ReservePages(const std::string& endpoint,uint64_t store,
    uint32_t layers,uint32_t capacity,uint32_t rows,bool writable,std::shared_ptr<Store> local) {
    Client client(endpoint,store,local);
    if(!store || !rows || !capacity || capacity%kPageTokens || client.layout().layers!=layers ||
        capacity>client.layout().capacity) throw std::invalid_argument("invalid reserved Store layout");
    auto out=std::make_shared<remote_du::PageSource>();
    out->store=store; out->layers=layers; out->rows=rows; out->capacity=capacity;
    out->handles.resize(rows); out->versions.resize(rows); out->boundTokens.resize(rows);
    out->bases.resize(uint64_t(layers)*rows*(capacity/kPageTokens),nullptr);
    out->offsets.resize(out->bases.size());
    const auto backing=client.Backing();
    out->mapping=local ? local->mapping():std::make_shared<Mapping>(backing.first,backing.second,false,-1,writable);
    return out;
}
std::shared_ptr<remote_du::PageSource> BindPages(const std::string& endpoint,uint64_t store,
    uint32_t layers,uint32_t capacity,const std::vector<Handle>& handles,const std::vector<uint64_t>& versions,
    std::shared_ptr<const remote_du::PageSource> previous,std::shared_ptr<Store> local) {
    if(handles.empty() || handles.size()!=versions.size() || !capacity || capacity%kPageTokens)
        throw std::invalid_argument("invalid BIND shape");
    auto life=std::make_shared<Lifetime>(endpoint,store,local);
    if(previous && (previous->store!=life->client.id() || previous->handles.size()!=handles.size() ||
        previous->layers!=layers || previous->capacity!=capacity || !previous->mapping))
        throw std::invalid_argument("REFRESH mapping identity mismatch");
    if(life->client.layout().layers!=layers || capacity>life->client.layout().capacity)
        throw std::invalid_argument("BIND layout does not match Store");
    auto out=std::make_shared<remote_du::PageSource>();
    out->store=life->client.id();
    out->layers=layers; out->rows=handles.size(); out->capacity=capacity; out->lifetime=life;
    out->handles=handles; out->versions=versions; out->boundTokens.resize(handles.size());
    if(previous) out->mapping=previous->mapping;
    else if(local) out->mapping=local->mapping();
    const auto pages=capacity/kPageTokens;
    out->bases.resize(uint64_t(layers)*handles.size()*pages,nullptr);
    out->offsets.resize(out->bases.size());
    life->leases.reserve(handles.size());
    std::vector<uint64_t> validOffsets;
    for(uint32_t row=0;row<handles.size();++row) {
        if(previous && previous->handles[row] && previous->handles[row]!=handles[row])
            throw std::invalid_argument("REFRESH changed bound request identity");
        if(!handles[row] && !versions[row] && previous && !previous->handles[row]) continue;
        // 先取得引用再读取快照，避免 CLOSE 与 Get 之间的竞态。
        life->client.Lease(handles[row],versions[row],1);
        life->leases.push_back({handles[row],versions[row],0});
        const auto s=life->client.Get(handles[row],versions[row]);
        if(s.layout.capacity!=capacity || s.done.pages>pages || s.refs.size()!=uint64_t(layers)*s.done.pages)
            throw std::invalid_argument("BIND capacity/page directory mismatch");
        if(!out->mapping) out->mapping=std::make_shared<Mapping>(s.backing,s.backingBytes,false);
        else if(s.backing!=out->mapping->path() || s.backingBytes!=out->mapping->bytes())
            throw std::invalid_argument("BIND backing changed");
        const auto bytes=out->mapping->bytes();
        if(previous && (versions[row]<previous->versions[row] || s.done.pages*kPageTokens<previous->boundTokens[row]))
            throw std::invalid_argument("REFRESH cannot move backwards");
        out->boundTokens[row]=s.done.pages*kPageTokens;
        for(uint32_t l=0;l<layers;++l) for(uint32_t p=0;p<s.done.pages;++p) {
            const auto ref=s.refs[uint64_t(l)*s.done.pages+p];
            if(ref.region!=1 || ref.offset>bytes || kPageBytes>bytes-ref.offset || ref.offset%kPageBytes)
                throw std::invalid_argument("invalid registered page reference");
            const auto index=(uint64_t(l)*handles.size()+row)*pages+p;
            if(previous && p<previous->boundTokens[row]/kPageTokens && previous->offsets[index]!=ref.offset)
                throw std::invalid_argument("REFRESH changed immutable page");
            out->bases[index]=out->mapping->data()+ref.offset;
            out->offsets[index]=ref.offset;
            if(!previous || p>=previous->boundTokens[row]/kPageTokens) validOffsets.push_back(ref.offset);
        }
    }
    out->mapping->PrefaultPages(validOffsets,bool(previous));
    return out;
}
}
