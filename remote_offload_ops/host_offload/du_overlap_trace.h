// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace remote_du {
// 仅 Poll owner 写入。预分配；热路径无锁、无分配、无文件 IO。
// 不进入 wire/设备注册区，不读取 worker 内部状态。
class OverlapTrace {
public:
    static constexpr uint32_t kCapacity=65536,kMissing=UINT32_MAX;
    struct Record {
        uint64_t generation=0,firstSeen=0,accepted=0,post=0,cqe=0;
        uint32_t layer=0,group=0;
        uint32_t batch=0;
        bool hasTraffic=false;
        uint32_t requests=0,ioCount=0,payloadBytes=0,metadataBytes=0,completionBytes=0,writeWqes=0;
        std::array<uint64_t,16> classify{};
        bool hasDetail=false;
        std::array<uint64_t,6> detailSum{},detailMax{};
        bool hasWorkspace=false;
        uint32_t workspaceBatch=0,workspaceHits=0;
        std::array<uint64_t,3> workspaceSum{},workspaceMax{};
    };
    explicit OverlapTrace(const std::string& path)
        : path_(path),records_(kCapacity),file_(path,std::ios::app),origin_(Now()) {
        if (!file_) throw std::runtime_error("cannot open DU overlap CSV: "+path);
        std::string header="session,generation,layer,group,first_seen_us,accepted_us,completion_post_us,completion_cqe_us,classify_union_mean_us,classify_union_max_us";
        for(const char* phase:{"classify_submit","classify_main_merge","classify_sibling_wait",
                              "classify_final","sibling_start_delay","sibling_merge"})
            header+=std::string(",")+phase+"_mean_us,"+phase+"_max_us";
        header+=",requests,io_count,payload_bytes,metadata_bytes,completion_bytes,reply_bytes,write_wqes";
        for(const char* phase:{"index_load","index_prefetch_prior","index_writeback"})
            header+=std::string(",")+phase+"_mean_us,"+phase+"_max_us";
        header+=",index_workspace_hits";
        if (file_.tellp()==0) file_<<header<<'\n';
        else {
            std::ifstream existing(path); std::string previous; std::getline(existing,previous);
            if(previous!=header) throw std::runtime_error("DU overlap CSV schema changed; use a new output file");
        }
        file_.flush();
        slots_.fill(kMissing); active_.fill(kMissing);
    }
    void Observe(uint32_t slot,uint64_t generation,uint32_t layer,uint32_t group,uint64_t firstSeen=0) {
        if (generations_[slot]==generation) return;
        generations_[slot]=generation;
        if (count_==records_.size()) { slots_[slot]=kMissing; ++dropped_; return; }
        slots_[slot]=count_;
        auto& r=records_[count_++];
        r.generation=generation; r.firstSeen=firstSeen ? firstSeen:Now(); r.layer=layer; r.group=group;
    }
    void Accept(uint32_t context,uint32_t slot) {
        active_[context]=slots_[slot];
        if (auto* r=Active(context)) r->accepted=Now();
    }
    uint64_t FirstSeen(uint32_t context) const {
        return active_[context]==kMissing ? 0:records_[active_[context]].firstSeen;
    }
    void CompletionPosted(uint32_t context) {
        if (auto* r=Active(context)) r->post=Now();
    }
    // 成功post后复制Host标量；ioCount为逐请求union miss之和，不是query引用数/WQE数。
    void Traffic(uint32_t context,uint32_t requests,uint32_t ioCount,uint32_t payloadBytes,
        uint32_t metadataBytes,uint32_t completionBytes,uint32_t writeWqes) {
        if (auto* r=Active(context)) {
            r->hasTraffic=true; r->requests=requests; r->ioCount=ioCount;
            r->payloadBytes=payloadBytes; r->metadataBytes=metadataBytes;
            r->completionBytes=completionBytes; r->writeWqes=writeWqes;
        }
    }
    void Cqe(uint32_t context) {
        if (auto* r=Active(context); r && r->post && !r->cqe) r->cqe=Now();
    }
    template<class Engine> void Classify(uint32_t context,uint32_t batch,const Engine& session) {
        if (auto* r=Active(context)) {
            r->batch=batch;
            for (uint32_t i=0;i<batch;++i) r->classify[i]=session.classifyNs(context,i);
        }
    }
    template<class Engine> void Detail(uint32_t context,uint32_t batch,const Engine& session) {
        if (auto* r=Active(context)) {
            r->hasDetail=true;
            r->detailSum.fill(0); r->detailMax.fill(0);
            for(uint32_t i=0;i<batch;++i) {
                const auto& phases=session.classifyDetailNs(context,i);
                for(size_t p=0;p<phases.size();++p) {
                    r->detailSum[p]+=phases[p]; r->detailMax[p]=std::max(r->detailMax[p],phases[p]);
                }
            }
        }
    }
    // Commit Done acquire后调用，避免读worker仍在修改的计时字段。
    template<class Engine> void Workspace(uint32_t context,const Engine& session) {
        if(auto* r=Active(context); r && session.indexWorkspaceEnabled()) {
            r->hasWorkspace=true; r->workspaceBatch=session.request(context).batch;
            for(uint32_t b=0;b<r->workspaceBatch;++b) {
                r->workspaceHits+=session.indexWorkspaceHit(context,b);
                const auto& ns=session.indexWorkspaceNs(context,b);
                for(size_t p=0;p<ns.size();++p) {
                    r->workspaceSum[p]+=ns[p]; r->workspaceMax[p]=std::max(r->workspaceMax[p],ns[p]);
                }
            }
        }
    }
    void Dump() {
        file_<<std::fixed<<std::setprecision(3);
        for (uint32_t i=0;i<count_;++i) {
            const auto& r=records_[i];
            file_<<origin_<<','<<r.generation<<','<<r.layer<<','<<r.group;
            for (uint64_t t:{r.firstSeen,r.accepted,r.post,r.cqe}) {
                file_<<','; if (t) file_<<double(t-origin_)/1000.0;
            }
            if (r.batch) {
                uint64_t sum=0,maximum=0;
                for (uint32_t b=0;b<r.batch;++b) {
                    sum+=r.classify[b]; maximum=std::max(maximum,r.classify[b]);
                }
                file_<<','<<double(sum)/(1000.0*r.batch)<<','<<maximum/1000.0;
            } else file_<<",,";
            for(size_t p=0;p<r.detailSum.size();++p) {
                if(r.hasDetail && r.batch)
                    file_<<','<<double(r.detailSum[p])/(1000.0*r.batch)<<','<<r.detailMax[p]/1000.0;
                else file_<<",,";
            }
            if(r.hasTraffic)
                file_<<','<<r.requests<<','<<r.ioCount<<','<<r.payloadBytes<<','<<r.metadataBytes
                     <<','<<r.completionBytes<<','<<(uint64_t(r.payloadBytes)+r.metadataBytes+r.completionBytes)
                     <<','<<r.writeWqes;
            else file_<<",,,,,,,";
            for(size_t p=0;p<r.workspaceSum.size();++p) {
                if(r.hasWorkspace) file_<<','<<double(r.workspaceSum[p])/(1000.0*r.workspaceBatch)
                    <<','<<r.workspaceMax[p]/1000.0;
                else file_<<",,";
            }
            file_<<','; if(r.hasWorkspace) file_<<r.workspaceHits;
            file_<<'\n';
        }
        file_.flush();
        if (!file_) throw std::runtime_error("cannot write DU overlap CSV: "+path_);
        std::printf("REMOTE_DU_OVERLAP_SAVED path=%s records=%u dropped=%u\n",path_.c_str(),count_,dropped_);
        std::fflush(stdout);
    }
private:
    static uint64_t Now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    Record* Active(uint32_t context) {
        return active_[context]==kMissing ? nullptr : &records_[active_[context]];
    }
    std::string path_;
    std::vector<Record> records_;
    std::ofstream file_;
    uint64_t origin_;
    std::array<uint64_t,8> generations_{};
    std::array<uint32_t,8> slots_;
    std::array<uint32_t,2> active_;
    uint32_t count_=0,dropped_=0;
};
} // namespace remote_du
