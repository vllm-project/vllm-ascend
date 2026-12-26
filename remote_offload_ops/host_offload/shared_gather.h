// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../aiv_urma/remote_du_protocol.h"
#include "du_roi_profile.h"
#include "du_slow_io.h"
#include "du_reply_memory.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace remote_du {
// 仅同一wrapper/NUMA的Host IPC，不进入wire。跨进程只能传文件offset，不能传VA或URMA句柄。
class SharedGather {
public:
    static constexpr uint32_t kPorts=16,kContexts=2,kTaskTokens=128;
    static constexpr uint32_t kMinChunkTokens=512*1024/kTokenBytes;
    static constexpr uint32_t kSegments=(kMaxMisses+kMinChunkTokens-1)/kMinChunkTokens;
    struct Source { std::string path; uint64_t bytes; uint32_t port; bool populate=false; };
private:
    static constexpr uint64_t kMagic=0x5348474154480002ULL;
    struct alignas(128) Segment { std::atomic<uint32_t> remaining{0}; };
    struct Span { uint64_t begin=0,end=0; uint32_t worker=0,request=0; };
    struct alignas(128) Context {
        // epoch:32 / task limit:16 / cursor:16；领取前只读原子，不提前读可复用metadata。
        std::atomic<uint64_t> claim{0};
        uint64_t generation=0;
        uint32_t count=0,chunkTokens=0,tasksPerSegment=0,tasks=0,segments=0;
        uint32_t batch=0,layer=0,group=0,copyOnly=0,timeIo=0;
        uint32_t offsets[17]{},rows[16]{};
        Span spans[kMaxMisses/kTaskTokens+kSegments];
        Segment progress[kSegments];
        uint64_t sources[kMaxMisses]{};
    };
    struct Endpoint { char path[1024]{}; uint64_t bytes=0; uint32_t port=0,populate=0; };
    struct Header {
        uint64_t magic=kMagic;
        uint32_t ports=0;
        char replyPath[128]{};
        uint64_t replyDevice=0,replyInode=0;
        Endpoint endpoints[kPorts];
        Context contexts[kPorts][kContexts];
    };
    class Map {
    public:
        Map(const std::string& path,uint64_t bytes,bool create,bool writable,bool populate=false):bytes_(bytes) {
            const int fd=open(path.c_str(),create ? O_RDWR|O_CREAT|O_EXCL : writable ? O_RDWR:O_RDONLY,0600);
            if(fd<0) throw std::runtime_error("shared Gather open failed: "+path);
            struct stat st{};
            if((create && ftruncate(fd,off_t(bytes))) || fstat(fd,&st) || uint64_t(st.st_size)!=bytes) {
                close(fd); throw std::runtime_error("shared Gather file size mismatch: "+path);
            }
            int flags=MAP_SHARED;
#ifdef MAP_POPULATE
            if(populate) flags|=MAP_POPULATE; // 冷启动建立peer reader PTE，不把首次映射推到Gather热路径。
#else
            (void)populate;
#endif
            data_=mmap(nullptr,bytes,PROT_READ|(writable ? PROT_WRITE:0),flags,fd,0);
            close(fd);
            if(data_==MAP_FAILED) { data_=nullptr; throw std::runtime_error("shared Gather mmap failed: "+path); }
        }
        ~Map() { if(data_) munmap(data_,bytes_); }
        Map(const Map&)=delete;
        uint8_t* data() const { return static_cast<uint8_t*>(data_); }
    private:
        void* data_=nullptr;
        uint64_t bytes_=0;
    };
    static constexpr uint64_t MetadataBytes() { return (sizeof(Header)+4095)&~uint64_t(4095); }
    // 每个端口的大页切片独立对齐；切片内部的 wire stride / ready offset 完全不变。
    static constexpr uint64_t ReplyBytes() { return ReplyMemory::RoundBytes(kContexts*kReplyStride+4096); }
    static uint64_t FileBytes(uint32_t ports) {
        if(!ports || ports>kPorts) throw std::invalid_argument("shared Gather needs 1..16 ports");
        return MetadataBytes();
    }
public:
    static uint64_t ArenaBytes(uint32_t ports) { return FileBytes(ports); }
    static uint64_t ReplyArenaBytes(uint32_t ports) { (void)FileBytes(ports); return ReplyBytes()*ports; }
    // wrapper 在 spawn 前创建并持有返回值直到 children drain。普通文件只保留 IPC metadata；
    // reply 为同一 hugetlb memfd，child 重开后取得独立 fd/VA，不通过继承裸指针共享。
    [[nodiscard]] static std::unique_ptr<ReplyMemory> Create(const std::string& path,const std::vector<Source>& sources) {
        if(sources.empty() || sources.size()>kPorts) throw std::invalid_argument("shared Gather needs 1..16 DU ports");
        for(const auto& s:sources) if(s.path.empty() || s.path.front()!='/' || s.path.size()>=1024 || !s.bytes)
            throw std::invalid_argument("invalid shared Gather source backing");
        auto reply=ReplyMemory::Create(ReplyArenaBytes(uint32_t(sources.size())));
        const auto replyPath=reply->path();
        if(replyPath.size()>=sizeof(Header::replyPath)) throw std::runtime_error("shared reply path too long");
        Map file(path,FileBytes(uint32_t(sources.size())),true,true);
        auto* h=new(file.data()) Header{};
        h->ports=uint32_t(sources.size());
        std::memcpy(h->replyPath,replyPath.c_str(),replyPath.size()+1);
        h->replyDevice=reply->device(); h->replyInode=reply->inode();
        for(size_t i=0;i<sources.size();++i) {
            std::memcpy(h->endpoints[i].path,sources[i].path.c_str(),sources[i].path.size()+1);
            h->endpoints[i].bytes=sources[i].bytes; h->endpoints[i].port=sources[i].port;
            h->endpoints[i].populate=sources[i].populate;
        }
        std::printf("MEMPOOL_GATHER_SHARED path=%s ports=%u task_tokens=%u reply_bytes_per_port=%llu "
            "reply_pages=hugetlb-2m new_threads=0 metadata_retained=1 reply_retained=0\n",
            path.c_str(),h->ports,kTaskTokens,(unsigned long long)ReplyBytes());
        return reply;
    }
    SharedGather(const std::string& path,uint32_t ports,uint32_t slot)
        :file_(path,FileBytes(ports),false,true),slot_(slot) {
        static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free,
            "shared Gather requires native interprocess atomics");
        header_=reinterpret_cast<Header*>(file_.data());
        if(header_->magic!=kMagic || header_->ports!=ports || slot>=ports || !ports || ports>kPorts)
            throw std::invalid_argument("shared Gather runtime mismatch");
        if(!std::memchr(header_->replyPath,'\0',sizeof(header_->replyPath)))
            throw std::invalid_argument("shared Gather reply path is not terminated");
        reply_=ReplyMemory::Open(header_->replyPath,ReplyArenaBytes(ports),header_->replyDevice,header_->replyInode);
    }
    // 只在建链、worker启动前调用；每个进程预映射本NUMA所有Store。无热路径open/mmap/RPC。
    void Attach(const std::string& backing,uint64_t bytes) {
        if(backing!=header_->endpoints[slot_].path || bytes!=header_->endpoints[slot_].bytes)
            throw std::invalid_argument("shared Gather source does not match wrapper endpoint");
        if(attached_) return;
        for(uint32_t p=0;p<header_->ports;++p) {
            const auto& e=header_->endpoints[p];
            maps_[p].reset(new Map(e.path,e.bytes,false,false,e.populate!=0));
        }
        attached_=true;
        std::printf("REMOTE_DU_GATHER_SHARED port=%u peers=%u task_tokens=%u reader_prefault=%s "
            "workers=existing parking=off\n",port(),header_->ports,kTaskTokens,
            header_->endpoints[slot_].populate ? "map_populate":"off");
    }
    uint32_t port() const { return header_->endpoints[slot_].port; }
    uint8_t* reply() const { return reply_->data()+uint64_t(slot_)*ReplyBytes(); }
    uint64_t replyBytes() const { return ReplyBytes(); }
    uint64_t* sources(uint32_t id) { return Own(id).sources; }
    void Begin(uint32_t id,const Request& request,bool copyOnly,uint32_t count,uint32_t chunkTokens,
        const uint32_t* offsets,const uint32_t* rows,bool timeIo) {
        auto& c=Own(id);
        if(!attached_ || !count || count>kMaxMisses || chunkTokens<kMinChunkTokens)
            throw std::invalid_argument("invalid shared Gather command");
        c.claim.store(0,std::memory_order_release);
        c.count=count; c.chunkTokens=chunkTokens; c.batch=request.batch;
        c.layer=request.layer; c.group=request.group; c.generation=request.generation;
        c.copyOnly=copyOnly; c.timeIo=timeIo;
        std::copy_n(offsets,c.batch+1,c.offsets); std::copy_n(rows,c.batch,c.rows);
        c.segments=(count+chunkTokens-1)/chunkTokens;
        c.tasksPerSegment=(chunkTokens+kTaskTokens-1)/kTaskTokens;
        const uint32_t last=count-(c.segments-1)*chunkTokens;
        c.tasks=(c.segments-1)*c.tasksPerSegment+(last+kTaskTokens-1)/kTaskTokens;
        for(uint32_t s=0;s<c.segments;++s) c.progress[s].remaining.store(
            s+1==c.segments ? (last+kTaskTokens-1)/kTaskTokens:c.tasksPerSegment,std::memory_order_relaxed);
        published_[id]=false; prefix_[id]=0;
    }
    // 单poll调用：所有Prepare job acquire完成后，再release发布完整offset/records/routes。
    void Publish(uint32_t id) {
        if(published_[id]) return;
        if(epochs_[id]==UINT32_MAX) throw std::runtime_error("shared Gather IPC epoch exhausted; restart Pool");
        ++epochs_[id];
        Own(id).claim.store((uint64_t(epochs_[id])<<32)|(Own(id).tasks<<16),std::memory_order_release);
        published_[id]=true;
    }
    bool Ready(uint32_t id,uint32_t begin,uint32_t count) {
        auto& c=Own(id);
        if(!published_[id]) return false;
        while(prefix_[id]<c.segments && c.progress[prefix_[id]].remaining.load(std::memory_order_acquire)==0)
            ++prefix_[id];
        return prefix_[id]>=(begin+count+c.chunkTokens-1)/c.chunkTokens;
    }
    GatherTiming Timing(uint32_t id,GatherTiming timing) const {
        const auto& c=Own(id);
        timing.begin=UINT64_MAX;
        for(uint32_t t=0;t<c.tasks;++t) {
            const auto& span=c.spans[t];
            timing.begin=std::min(timing.begin,span.begin);
            timing.workerMaxNs=std::max(timing.workerMaxNs,span.end-span.begin);
            timing.startDelayMaxNs=std::max(timing.startDelayMaxNs,span.begin-timing.dispatch);
            if(span.end>timing.end) {
                timing.end=span.end; timing.lastBegin=span.begin;
                timing.lastWorker=span.worker; timing.lastRequest=span.request;
            }
        }
        timing.lastRow=c.rows[timing.lastRequest];
        return timing;
    }
    // 每次至多领取128 token；跨端口轮转，不为单token竞争原子计数，不访问DU可变状态。
    bool Work(uint32_t worker,uint32_t& cursor,roi::Buffer* profile) {
        const uint32_t contexts=header_->ports*kContexts;
        for(uint32_t n=0;n<contexts;++n) {
            const uint32_t idx=(cursor+n)%contexts,p=idx/kContexts,id=idx%kContexts;
            auto& c=header_->contexts[p][id];
            auto claim=c.claim.load(std::memory_order_acquire);
            if(!claim) continue;
            const uint32_t task=uint32_t(claim)&0xffffU,limit=(uint32_t(claim)>>16);
            if(task>=limit || !c.claim.compare_exchange_strong(claim,claim+1,std::memory_order_acq_rel)) continue;
            cursor=(idx+1)%contexts;
            const uint32_t segment=task/c.tasksPerSegment;
            const uint32_t begin=segment*c.chunkTokens+(task%c.tasksPerSegment)*kTaskTokens;
            const uint32_t end=std::min({begin+kTaskTokens,(segment+1)*c.chunkTokens,c.count});
            const uint64_t start=c.timeIo ? IoNow():0;
            uint32_t b=uint32_t(std::upper_bound(c.offsets,c.offsets+c.batch+1,begin)-c.offsets)-1;
            for(uint32_t pos=begin;pos<end;) {
                const uint32_t stop=std::min(end,c.offsets[b+1]);
                if(profile) profile->current={c.generation,c.layer,c.group,c.rows[b],stop-pos,c.copyOnly,header_->endpoints[p].port};
                {
                    roi::Scope scope(profile,roi::GATHER);
                    auto* dst=reply_->data()+uint64_t(p)*ReplyBytes()+id*kReplyStride+kPayloadOffset;
                    const auto* src=maps_[p]->data();
                    for(;pos<stop;++pos) std::memcpy(dst+uint64_t(pos)*kTokenBytes,src+c.sources[pos],kTokenBytes);
                }
                if(pos<end) do { ++b; } while(b<c.batch && c.offsets[b+1]==pos);
            }
            if(c.timeIo) {
                // 每task独写；同已有remaining release发布，不增加日志、锁或统计原子竞争。
                c.spans[task]={start,IoNow(),port()*100+worker,b};
            }
            ++counters_[worker].tasks; counters_[worker].foreign+=p!=slot_;
            counters_[worker].bytes+=uint64_t(end-begin)*kTokenBytes;
            // 这是此task最后一次访问Context，所有ROI/拷贝/计时先于发布。
            c.progress[segment].remaining.fetch_sub(1,std::memory_order_acq_rel);
            return true;
        }
        cursor=(cursor+1)%contexts;
        return false;
    }
    void Print(uint32_t workers) const {
        uint64_t tasks=0,foreign=0,bytes=0;
        for(uint32_t w=0;w<workers;++w) { tasks+=counters_[w].tasks; foreign+=counters_[w].foreign; bytes+=counters_[w].bytes; }
        std::printf("REMOTE_DU_GATHER_SHARED_SUMMARY port=%u tasks=%llu foreign_tasks=%llu bytes=%llu\n",
            port(),(unsigned long long)tasks,(unsigned long long)foreign,(unsigned long long)bytes);
    }
    template<class F> void Regions(F region) const {
        region("reply",reply_->data(),ReplyBytes()*header_->ports);
        for(uint32_t p=0;p<header_->ports;++p) region("kv_store",maps_[p]->data(),header_->endpoints[p].bytes);
    }
private:
    Context& Own(uint32_t id) { return header_->contexts[slot_][id]; }
    const Context& Own(uint32_t id) const { return header_->contexts[slot_][id]; }
    struct alignas(128) Counts { uint64_t tasks=0,foreign=0,bytes=0; };
    Map file_;
    std::unique_ptr<ReplyMemory> reply_;
    Header* header_=nullptr;
    uint32_t slot_;
    std::array<std::unique_ptr<Map>,kPorts> maps_;
    std::array<Counts,32> counters_{};
    uint32_t epochs_[2]{},prefix_[2]{};
    bool published_[2]{},attached_=false;
};
} // namespace remote_du
