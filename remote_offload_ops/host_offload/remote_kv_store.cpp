// SPDX-License-Identifier: Apache-2.0
#include "remote_kv_store.h"
#include "numa_memory.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace remote_store {
std::string DuStorePrefaultMode(const char* value) {
    if(!value) value=std::getenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT");
    const std::string mode=value ? value:"read";
    if(mode!="read" && mode!="off") throw std::invalid_argument("DU Store prefault must be read or off");
    return mode;
}
std::string StoreThpMode(const char* value) {
    if(!value) value=std::getenv("REMOTE_OFFLOAD_STORE_THP");
    const std::string mode=value ? value:"default";
    if(mode!="default" && mode!="madvise" && mode!="never")
        throw std::invalid_argument("Store THP must be default, madvise or never");
    return mode;
}
namespace {
size_t ThpAlignment(int fd,const std::string& mode) {
    if(mode=="default") return 0;
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_NOHUGEPAGE)
    struct statfs info{};
    if(fstatfs(fd,&info) || info.f_type!=TMPFS_MAGIC)
        throw std::runtime_error("--store-thp requires tmpfs KV backing; check findmnt -T <backing-dir>");
    if(mode=="never") return 0;
    size_t pmd=0; std::ifstream in("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size"); in>>pmd;
    const long page=sysconf(_SC_PAGESIZE);
    if(page<=0 || pmd<size_t(page) || (pmd&(pmd-1)) || pmd%size_t(page))
        throw std::runtime_error("cannot read supported THP PMD size; check kernel THP support/sysfs");
    return pmd;
#else
    (void)fd;
    throw std::runtime_error("--store-thp madvise/never requires Linux THP support");
#endif
}
void* MapBacking(int fd,size_t bytes,int protection,size_t alignment) {
#if defined(__linux__)
    if(alignment && bytes>=alignment) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        const size_t rounded=(bytes+page-1)&~(page-1),reserved=rounded+alignment;
        // 只预留VA，不触页；MAP_FIXED只替换自己持有的PROT_NONE窗口。
        void* window=mmap(nullptr,reserved,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(window==MAP_FAILED) return MAP_FAILED;
        const uintptr_t base=reinterpret_cast<uintptr_t>(window);
        const uintptr_t aligned=(base+alignment-1)&~(uintptr_t(alignment)-1);
        void* ptr=mmap(reinterpret_cast<void*>(aligned),bytes,protection,MAP_SHARED|MAP_FIXED,fd,0);
        if(ptr==MAP_FAILED) {
            const int error=errno; munmap(window,reserved); errno=error; return MAP_FAILED;
        }
        const size_t prefix=aligned-base,suffix=reserved-prefix-rounded;
        if(prefix) munmap(window,prefix);
        if(suffix) munmap(reinterpret_cast<void*>(aligned+rounded),suffix);
        return ptr;
    }
#else
    (void)alignment;
#endif
    return mmap(nullptr,bytes,protection,MAP_SHARED,fd,0);
}
}
Mapping::Mapping(const std::string& path,uint64_t bytes,bool create,int numaNode,bool writable)
    :bytes_(bytes),path_(path),created_(create) {
    if (!bytes || bytes>uint64_t(std::numeric_limits<int64_t>::max()))
        throw std::invalid_argument("invalid backing size");
    const auto thp=StoreThpMode();
    const auto storeNodes=StoreNumaNodes();
    int fd=::open(path.c_str(),create ? O_RDWR|O_CREAT|O_EXCL : (writable ? O_RDWR:O_RDONLY),0600);
    if (fd<0) throw std::runtime_error("open backing failed: "+path);
    size_t alignment=0;
    try {
        if(numaNode>=0 || storeNodes!="local") RequireTmpfsBacking(fd);
        alignment=ThpAlignment(fd,thp);
    } catch(...) { ::close(fd); throw; }
    struct stat st{};
    bool ok=create ? ftruncate(fd,off_t(bytes))==0 : fstat(fd,&st)==0 && uint64_t(st.st_size)==bytes;
    void* ptr=ok ? MapBacking(fd,bytes,(create || writable) ? PROT_READ|PROT_WRITE : PROT_READ,alignment) : MAP_FAILED;
    ::close(fd);
    if (ptr==MAP_FAILED) throw std::runtime_error("map backing failed: "+path);
    try {
        if(storeNodes!="local") InterleaveStoreMemory(storeNodes,ptr,bytes);
        else if(numaNode>=0) BindNumaMemory(numaNode,ptr,bytes);
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_NOHUGEPAGE)
        if(thp!="default" && madvise(ptr,bytes,thp=="madvise" ? MADV_HUGEPAGE:MADV_NOHUGEPAGE))
            throw std::runtime_error("Store madvise "+thp+" failed: "+std::strerror(errno));
#endif
    } catch(...) { munmap(ptr,bytes); throw; }
    if(storeNodes!="local") std::fprintf(stderr,
        "MEMPOOL_STORE_NUMA_MAPPING pid=%ld policy=interleave nodes=%s va=%p bytes=%llu migration=0 backing=%s\n",
        long(getpid()),storeNodes.c_str(),ptr,(unsigned long long)bytes,path.c_str());
    if(thp!="default") std::fprintf(stderr,
        "MEMPOOL_THP_MAPPING pid=%ld role=%s mode=%s va=%p bytes=%llu pmd_bytes=%zu "
        "advice=accepted allocated_hugepages=unverified backing=%s\n",
        long(getpid()),create ? "store":(writable ? "du_put":"du_reader"),thp.c_str(),ptr,
        (unsigned long long)bytes,alignment,path.c_str());
    data_=static_cast<uint8_t*>(ptr);
}
Mapping::~Mapping() { if (data_) munmap(data_,bytes_); }
void Mapping::PopulateForWrite() {
    if(writePopulated_) return;
    if(!created_) throw std::logic_error("whole-arena write population requires a new Store backing");
    const long systemPage=sysconf(_SC_PAGESIZE);
    if(systemPage<=0) throw std::runtime_error("cannot read system page size for Store population");
    const auto begin=std::chrono::steady_clock::now();
    const char* method="write_touch";
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if(!madvise(data_,bytes_,MADV_POPULATE_WRITE)) method="madv_populate_write";
    else if(errno!=EINVAL && errno!=ENOSYS && errno!=EOPNOTSUPP)
        throw std::runtime_error("Store write population failed: "+std::string(std::strerror(errno)));
    else
#endif
    {
        // 只允许在新建 O_EXCL backing 上执行；与已有 PUT/reader 并发调用不合法。
        for(uint64_t pos=0;pos<bytes_;pos+=uint64_t(systemPage))
            *reinterpret_cast<volatile uint8_t*>(data_+pos)=0;
    }
    writePopulated_=true;
    const uint64_t page=uint64_t(systemPage);
    populated_={{0,(bytes_+page-1)/page*page}};
    std::fprintf(stderr,"MEMPOOL_ARENA_POPULATED pid=%ld bytes=%llu method=%s elapsed_us=%.3f\n",
        long(getpid()),(unsigned long long)bytes_,method,
        std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count());
}
uint64_t Mapping::PrefaultPages(const std::vector<uint64_t>& offsets,bool refresh) {
    if(DuStorePrefaultMode()=="off") return 0;
    const auto start=std::chrono::steady_clock::now();
    using Range=std::pair<uint64_t,uint64_t>;
    const long systemPage=sysconf(_SC_PAGESIZE);
    if(systemPage<=0) throw std::runtime_error("cannot read system page size for DU prefault");
    const uint64_t page=uint64_t(systemPage);
    auto merge=[](std::vector<Range> ranges) {
        std::sort(ranges.begin(),ranges.end());
        std::vector<Range> result;
        for(auto r:ranges) {
            if(!result.empty() && r.first<=result.back().second)
                result.back().second=std::max(result.back().second,r.second);
            else result.push_back(r);
        }
        return result;
    };
    std::vector<Range> ranges;
    ranges.reserve(offsets.size());
    for(auto offset:offsets) {
        if(offset>bytes_ || kPageBytes>bytes_-offset) throw std::invalid_argument("prefault outside backing");
        ranges.emplace_back(offset/page*page,(offset+kPageBytes+page-1)/page*page);
    }
    ranges=merge(std::move(ranges));
    std::vector<Range> pending;
    size_t old=0;
    for(auto r:ranges) {
        auto begin=r.first;
        while(old<populated_.size() && populated_[old].second<=begin) ++old;
        for(size_t i=old;i<populated_.size() && populated_[i].first<r.second;++i) {
            if(begin<populated_[i].first) pending.emplace_back(begin,populated_[i].first);
            begin=std::max(begin,populated_[i].second);
        }
        if(begin<r.second) pending.emplace_back(begin,r.second);
    }
    uint64_t bytes=0; for(auto r:pending) bytes+=r.second-r.first;
    std::fprintf(stderr,"DU_STORE_PREFAULT_BEGIN pid=%ld phase=%s new_pages=%llu bytes=%llu page_bytes=%llu\n",
        long(getpid()),refresh ? "refresh":"bind",(unsigned long long)(bytes/page),
        (unsigned long long)bytes,(unsigned long long)page);
    const char* method="read_touch";
#if defined(__linux__) && defined(MADV_POPULATE_READ)
    bool populate=true;
    method="madv_populate_read";
#endif
    for(auto r:pending) for(uint64_t begin=r.first;begin<r.second;) {
        const auto end=std::min(r.second,begin+64*1024*1024);
#if defined(__linux__) && defined(MADV_POPULATE_READ)
        if(populate) {
            if(!madvise(data_+begin,size_t(end-begin),MADV_POPULATE_READ)) { begin=end; continue; }
            if(errno!=EINVAL && errno!=ENOSYS && errno!=EOPNOTSUPP)
                throw std::runtime_error("DU Store prefault failed: "+std::string(std::strerror(errno)));
            populate=false; method="read_touch_fallback";
        }
#endif
        for(uint64_t pos=begin;pos<end;pos+=page) (void)*reinterpret_cast<const volatile uint8_t*>(data_+pos);
        begin=end;
    }
    ranges.insert(ranges.end(),populated_.begin(),populated_.end());
    populated_=merge(std::move(ranges));
    const auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    std::fprintf(stderr,"DU_STORE_PREFAULT_END pid=%ld phase=%s method=%s new_pages=%llu bytes=%llu elapsed_us=%.3f\n",
        long(getpid()),refresh ? "refresh":"bind",method,(unsigned long long)(bytes/page),(unsigned long long)bytes,us);
    return bytes;
}
Store::Store(std::string path,Layout layout,uint64_t bytes,int numaNode)
    :layout_(layout),path_(std::move(path)),bytes_(bytes),id_(0),
     mapping_(std::make_shared<Mapping>(path_,bytes,true,numaNode)),
     nextByLayer_(layout.layers,0),pagesPerLayer_(layout.layers ? bytes/kPageBytes/layout.layers : 0) {
    if (!layout.layers || layout.layers>128 || !layout.requests || !layout.capacity ||
        layout.capacity>uint32_t(INT32_MAX) || !pagesPerLayer_)
        throw std::invalid_argument("invalid Store capacity/layout");
    std::random_device random;
    id_=((uint64_t(random())<<32)|random())&uint64_t(INT64_MAX);
    if (!id_) id_=1;
}
Store::Request& Store::Find(Handle handle) {
    auto it=requests_.find(handle);
    if (it==requests_.end() || it->second.closed) throw std::invalid_argument("unknown or closed Store request");
    return it->second;
}
Handle Store::Create(uint64_t ns,uint64_t request,uint32_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!capacity || capacity>layout_.capacity || ns>uint64_t(INT64_MAX) || request>uint64_t(INT64_MAX))
        throw std::invalid_argument("invalid request identity/capacity");
    auto key=std::make_pair(ns,request);
    auto found=keys_.find(key);
    if (found!=keys_.end()) {
        if (Find(found->second).capacity!=capacity) throw std::invalid_argument("CREATE capacity conflict");
        return found->second;
    }
    if (requests_.size()>=layout_.requests) throw std::runtime_error("Store request capacity exhausted");
    Request r; r.capacity=capacity; r.pageCapacity=(capacity+kPageTokens-1)/kPageTokens;
    r.refs.resize(uint64_t(layout_.layers)*r.pageCapacity);
    r.ready.resize(r.refs.size(),0); r.layerPrefix.resize(layout_.layers,0);
    r.versions.reserve(r.pageCapacity); // 最多每完成一个新页前缀产生一个版本
    const auto handle=nextHandle_++;
    requests_.emplace(handle,std::move(r)); keys_.emplace(key,handle);
    return handle;
}
void Store::Put(uint32_t layer,const std::vector<Handle>& handles,const std::vector<uint32_t>& pages,
    const uint8_t* data,size_t bytes) {
    if (layer>=layout_.layers || handles.size()!=pages.size() || bytes!=handles.size()*kPageBytes)
        throw std::invalid_argument("PUT shape/layout mismatch");
    if(handles.empty()) return;
    std::vector<PutTarget> targets; targets.reserve(handles.size());
    for(size_t i=0;i<handles.size();++i) targets.push_back({handles[i],layer,pages[i]});
    auto reserved=ReservePut(0,targets);
    // 目的页互不重叠且pending阻止CLOSE；大块复制不占用Store目录锁。
    for(size_t i=0;i<handles.size();++i)
        std::memcpy(mapping_->data()+reserved.refs[i].offset,data+i*kPageBytes,kPageBytes);
    CompletePut(reserved.id,true);
}
PutReservation Store::ReservePut(uint64_t writer,const std::vector<PutTarget>& targets) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(targets.empty()) throw std::invalid_argument("empty PUT reservation");
    std::set<std::tuple<Handle,uint32_t,uint32_t>> unique;
    std::vector<uint64_t> counts(layout_.layers);
    for(const auto& t:targets) {
        auto& r=Find(t.handle);
        if(t.layer>=layout_.layers || t.page>=r.capacity/kPageTokens ||
            !unique.emplace(t.handle,t.layer,t.page).second ||
            r.ready[uint64_t(t.layer)*r.pageCapacity+t.page])
            throw std::invalid_argument("PUT duplicate, partial or out-of-range page");
        ++counts[t.layer];
    }
    auto& ranges=writerRanges_[writer];
    if(ranges.empty()) ranges.resize(layout_.layers);
    for(uint32_t l=0;l<layout_.layers;++l)
        if(counts[l]>ranges[l].end-ranges[l].next+pagesPerLayer_-nextByLayer_[l])
            throw std::runtime_error("Store backing exhausted");
    PutReservation out; out.id=nextPut_++; out.refs.reserve(targets.size());
    puts_.emplace(out.id,targets); // 分配失败必须发生在修改任何页之前。
    for(const auto& t:targets) {
        auto& range=ranges[t.layer];
        if(range.next==range.end) {
            const uint64_t chunk=std::min(pagesPerLayer_-nextByLayer_[t.layer],
                std::max(counts[t.layer],writer ? uint64_t(16):uint64_t(1)));
            range={nextByLayer_[t.layer],nextByLayer_[t.layer]+chunk};
            nextByLayer_[t.layer]+=chunk;
        }
        const uint64_t offset=(uint64_t(t.layer)*pagesPerLayer_+range.next++)*kPageBytes;
        --counts[t.layer];
        auto& r=Find(t.handle);
        const auto idx=uint64_t(t.layer)*r.pageCapacity+t.page;
        r.refs[idx]={1,offset}; r.ready[idx]=2; ++r.pending;
        out.refs.push_back(r.refs[idx]);
    }
    return out;
}
void Store::CompletePut(uint64_t reservation,bool success) {
    std::lock_guard<std::mutex> lock(mutex_);
    CompletePutLocked(reservation,success);
}
std::vector<Done> Store::CompletePutAndGetDone(uint64_t reservation,bool success,const std::vector<Handle>& handles) {
    std::lock_guard<std::mutex> lock(mutex_);
    // 先验证读回集合，避免非法调用在完成后才抛异常。
    for(auto h:handles) if(h) (void)Find(h);
    if(reservation) CompletePutLocked(reservation,success);
    return CurrentDoneLocked(handles);
}
void Store::CompletePutLocked(uint64_t reservation,bool success) {
    auto put=puts_.find(reservation);
    if(put==puts_.end()) throw std::invalid_argument("unknown/completed PUT reservation");
    std::set<Handle> changed;
    for(const auto& t:put->second) {
        auto& r=Find(t.handle);
        r.ready[uint64_t(t.layer)*r.pageCapacity+t.page]=success ? 1:3;
        --r.pending;
        auto& end=r.layerPrefix[t.layer];
        while(end<r.pageCapacity && r.ready[uint64_t(t.layer)*r.pageCapacity+end]==1) ++end;
        changed.insert(t.handle);
    }
    // 一次批量完成只按请求计算共同前缀，不为每页重复扫描全部层。
    for(auto h:changed) {
        auto& r=Find(h);
        auto prefix=*std::min_element(r.layerPrefix.begin(),r.layerPrefix.end());
        if (prefix>r.prefix) { r.prefix=prefix; r.versions.push_back(prefix); }
    }
    puts_.erase(put);
    // mutex unlock / wait lock 是目录发布的 release/acquire 边界。
    changed_.notify_all();
}
uint32_t Store::VersionPages(Request& r,uint64_t version) {
    if (!version || version>r.versions.size()) throw std::invalid_argument("unknown page table version");
    return r.versions[version-1];
}
std::vector<Done> Store::CurrentDone(const std::vector<Handle>& handles) {
    std::lock_guard<std::mutex> lock(mutex_);
    return CurrentDoneLocked(handles);
}
std::vector<Done> Store::CurrentDoneLocked(const std::vector<Handle>& handles) {
    std::vector<Done> result; result.reserve(handles.size());
    for(auto h:handles) {
        if(!h) { result.push_back({}); continue; }
        auto& r=Find(h); result.push_back({h,r.versions.size(),r.prefix});
    }
    return result;
}
std::vector<Done> Store::Wait(const std::vector<Handle>& handles,const std::vector<uint32_t>& pages,uint32_t timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (handles.size()!=pages.size()) throw std::invalid_argument("PUT_DONE shape mismatch");
    for (size_t i=0;i<handles.size();++i)
        if (!pages[i] || pages[i]>Find(handles[i]).capacity/kPageTokens)
            throw std::invalid_argument("invalid PUT_DONE target");
    const auto ready=[&] { for (size_t i=0;i<handles.size();++i) if (Find(handles[i]).prefix<pages[i]) return false; return true; };
    if (!changed_.wait_for(lock,std::chrono::milliseconds(timeout),ready)) throw std::runtime_error("PUT_DONE timeout");
    std::vector<Done> result; result.reserve(handles.size());
    for (auto handle:handles) { auto& r=Find(handle); result.push_back({handle,r.versions.size(),r.prefix}); }
    return result;
}
Snapshot Store::Get(Handle handle,uint64_t version) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& r=Find(handle); const auto pages=VersionPages(r,version);
    Snapshot s; s.store=id_; s.done={handle,version,pages}; s.layout=layout_; s.layout.capacity=r.capacity;
    s.backing=path_; s.backingBytes=bytes_; s.refs.reserve(uint64_t(layout_.layers)*pages);
    for (uint32_t l=0;l<layout_.layers;++l)
        s.refs.insert(s.refs.end(),r.refs.begin()+uint64_t(l)*r.pageCapacity,r.refs.begin()+uint64_t(l)*r.pageCapacity+pages);
    return s;
}
void Store::Lease(Handle handle,uint64_t version,int delta) {
    std::lock_guard<std::mutex> lock(mutex_); auto& r=Find(handle); (void)VersionPages(r,version);
    if (delta==1) ++r.leases;
    else if (delta==-1 && r.leases) --r.leases;
    else if (delta) throw std::invalid_argument("invalid Store lease transition");
}
DebugPages Store::DebugRead(Handle handle,uint32_t layer,uint32_t first,uint32_t count,uint64_t version) {
    if(layer>=layout_.layers || !count || count>kMaxDebugPages)
        throw std::invalid_argument("DEBUG_READ expects a valid layer and 1..16 pages");
    DebugPages out; out.bytes.resize(uint64_t(count)*kPageBytes);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it=requests_.find(handle);
        if(it==requests_.end()) throw std::invalid_argument("unknown Store request");
        auto& r=it->second;
        if(!version) version=r.versions.size();
        const auto pages=VersionPages(r,version);
        if(first>pages || count>pages-first) throw std::invalid_argument("DEBUG_READ exceeds PUT_DONE version");
        out.done={handle,version,pages}; out.layer=layer; out.first=first; out.count=count; out.closed=r.closed;
        for(uint32_t i=0;i<count;++i) {
            const auto ref=r.refs[uint64_t(layer)*r.pageCapacity+first+i];
            std::memcpy(out.bytes.data()+uint64_t(i)*kPageBytes,mapping_->data()+ref.offset,kPageBytes);
        }
    } // 返回拥有的副本；网络发送不持Store锁，不改变lease或生命周期。
    return out;
}
void Store::Close(const std::vector<Handle>& handles) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto h:handles) if (Find(h).leases || Find(h).pending)
        throw std::runtime_error("request still bound or PUT pending; drain before CLOSE");
    for (auto h:handles) Find(h).closed=true;
    // 首版只逻辑关闭，backing 到作业退出后由显式管理者回收。
}
} // namespace remote_store
