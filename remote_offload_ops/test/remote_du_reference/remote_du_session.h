// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sorted_du.h"
#include "../../host_offload/cpu_placement.h"
#include "../../aiv_urma/remote_du_protocol.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
namespace remote_du {
struct ExecutionOptions {
    uint32_t concurrency=1, workers=0;
    bool copyTopk=false, workerFirstTouch=false, allocateKv=true;
    bool optimized=false, commitDetail=false, classifyDetail=false;
    sorted_du::ClassifyOptions classify{};
};
// 线上 Pool 单独选择默认值；离线 replay/参考 State 的 baseline 默认值不变。
inline void ConfigurePoolClassifier(ExecutionOptions& options,std::string& algorithm) {
    using sorted_du::Classifier;
    if (algorithm.empty()) algorithm=options.optimized ? "baseline" : "pairwise_unchecked";
    sorted_du::ClassifyOptions classify;
    if (algorithm=="baseline") classify.algorithm=Classifier::Baseline;
    else if (algorithm=="pairwise") classify.algorithm=Classifier::Pairwise;
    else if (algorithm=="pairwise_unchecked") classify.algorithm=Classifier::PairwiseUnchecked;
    else throw std::invalid_argument("du classifier: baseline/pairwise/pairwise_unchecked");
    if (options.optimized && algorithm!="baseline")
        throw std::invalid_argument("--du-optimized requires baseline; do not mix classifier and Commit experiments");
    options.classify=classify; // none 预取；不切换 sentinel/rank/SoA。
}
// 单控制线程推进两个上下文，worker 不访问 SQ/CQ。
class Session {
public:
    using Clock=std::chrono::steady_clock;
    static uint64_t Ns(Clock::time_point t)
    { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count(); }
    struct Profile {
        uint64_t classifyMaxNs=0,classifySumNs=0,allocateMaxNs=0,prepareMaxNs=0;
        uint64_t indexUpdateMaxNs=0,indexUpdateSumNs=0,indexUpdateNs=0,topkCopyMaxNs=0;
        uint64_t compactMaxNs=0,ownersMaxNs=0,finalizeMaxNs=0;
    };
    struct Sample {
        uint32_t row=0,layer=0;
        uint64_t classify=0,allocate=0,prepare=0,commit=0,copy=0,detail[3]{},classifyPhases[4]{};
    };
    static bool ValidInit(const Init& i) {
        // 离线 capture 的 Init/Request 未变，允许重放 v1 数据；生产建链仍严格只接受 v2。
        return (i.version==1 || i.version==kVersion) && i.requests>0 && i.requests<=32 &&
            i.batch>0 && i.batch<=i.requests && i.layers>0 && i.layers<=128 &&
            i.sourceCapacity>=8192 && i.sourceCapacity<=(1U<<18) && i.sourceCapacity%128==0 &&
            i.slots>=kTopk && i.slots<=i.sourceCapacity && i.slots%128==0 && i.tailTokens==256;
    }
    Session(const Init& init,const std::vector<int32_t>& owners,
        const std::vector<uint32_t>& cpus={},ExecutionOptions options={})
        : init_(init),options_(options),busy_(uint64_t(init.layers)*init.requests,0)
    {
        if (!ValidInit(init) || owners.size()!=uint64_t(init.layers)*init.requests*init.slots ||
            options.concurrency<1 || options.concurrency>2)
            throw std::invalid_argument("invalid remote DU configuration");
        workersCount_=options.workers ? options.workers : std::min(init.batch,kMaxGroup)*options.concurrency;
        if (!workersCount_ || workersCount_>options.concurrency*16 || (!cpus.empty() && cpus.size()<workersCount_))
            throw std::invalid_argument("need one CPU per active DU worker");
        CheckCpuList(cpus);
        states_.resize(uint64_t(init.layers)*init.requests);
        for (size_t i=0;i<states_.size();++i) {
            std::vector<uint8_t> seen(init.sourceCapacity);
            for (uint32_t j=0;j<init.slots;++j) {
                const int32_t t=owners[i*init.slots+j];
                if (t>=0 && (uint32_t(t)>=init.sourceCapacity || seen[t]++))
                    throw std::invalid_argument("invalid/duplicate resident token");
            }
            if (!options.workerFirstTouch) InitState(i,owners);
        }
        if (options.allocateKv) {
            backing_.resize(uint64_t(init.layers)*init.requests*init.sourceCapacity*kTokenBytes);
            pageBases_.resize(uint64_t(init.layers)*init.requests*(init.sourceCapacity/kPageTokens));
            for (uint64_t p=0;p<pageBases_.size();++p) pageBases_[p]=backing_.data()+p*kPageTokens*kTokenBytes;
            for (uint32_t l=0;l<init.layers;++l) for (uint32_t r=0;r<init.requests;++r)
                for (uint32_t t=0;t<init.sourceCapacity;++t) FillToken(Token(l,r,t),r,l,t,init.seed);
        }
        try {
            for (uint32_t w=0;w<workersCount_;++w)
                workers_[w]=std::thread([this,w,&owners,&cpus] {
                    try {
                        BindAndReport("du",w,cpus.empty() ? -1 : int(cpus[w]));
                        if (options_.workerFirstTouch)
                            for (size_t i=w;i<states_.size();i+=workersCount_) InitState(i,owners);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr,"REMOTE_DU worker init failed: %s\n",e.what()); initFailed_.store(true);
                    }
                    initialized_.fetch_add(1,std::memory_order_release);
                    Worker(w);
                });
            while (initialized_.load(std::memory_order_acquire)!=workersCount_) {}
            if (initFailed_) throw std::runtime_error("DU affinity/initialization failed");
        } catch (...) { Stop(); throw; }
    }
    ~Session() { Stop(); }
    Session(const Session&)=delete;
    const Init& config() const { return init_; }
    uint32_t concurrency() const { return options_.concurrency; }
    const Profile& profile(uint32_t c=0) const { return contexts_[c].profile; }
    const Response& response(uint32_t c) const { return contexts_[c].response; }
    const Request& request(uint32_t c) const { return contexts_[c].request; }
    bool active(uint32_t c) const { return contexts_[c].active; }
    Sample sample(uint32_t c,uint32_t i) const { return jobs_[c*16+i].sample; }
    const std::vector<int32_t>& owners(uint32_t layer,uint32_t row) const
    { return states_[uint64_t(layer)*init_.requests+row]->owners(); }

    // 返回 false 时不消费命令：对应 request/layer 仍由在途上下文持有。
    bool Start(uint32_t id,const Request& r,const Descriptor* d,const int32_t* topk,uint8_t* reply) {
        auto& c=contexts_[id];
        if (c.active) return false;
        c=Context{}; c.request=r; c.reply=reply; c.response.generation=r.generation;
        const auto bad=[&](uint32_t status) { c.active=true; c.phase=4; c.response.status=status; return true; };
        if ((r.version!=1 && r.version!=kVersion) || !r.generation || r.mode!=kMode || r.layer>=init_.layers ||
            !r.batch || r.batch>kMaxGroup || r.batch>init_.batch ||
            r.payloadBytes!=r.batch*kQueries*kTopk*4U) return bad(BAD_REQUEST);
        for (uint32_t i=0;i<r.batch;++i) {
            if (!d[i].requestHandle || d[i].requestHandle>init_.requests || d[i].kvVersion!=1 ||
                d[i].tailBegin!=init_.sourceCapacity ||
                d[i].committedTokens!=init_.sourceCapacity+init_.tailTokens) return bad(BAD_REQUEST);
            c.rows[i]=uint32_t(d[i].requestHandle-1);
            for (uint32_t j=0;j<i;++j) if (c.rows[i]==c.rows[j]) return bad(BAD_REQUEST);
            for (uint32_t q=0;q<4;++q)
                if (d[i].validTopk[q]!=kTopk || d[i].queryLengths[q]!=d[i].committedTokens+q+1)
                    return bad(BAD_REQUEST);
        }
        for (uint32_t i=0;i<r.batch;++i)
            if (busy_[uint64_t(r.layer)*init_.requests+c.rows[i]]) return false;
        c.active=c.locked=true;
        for (uint32_t i=0;i<r.batch;++i) {
            const size_t state=uint64_t(r.layer)*init_.requests+c.rows[i];
            busy_[state]=1;
            auto& j=jobs_[id*16+i];
            j.state=states_[state].get(); j.topk=topk+i*kCapacity;
            j.generation=r.generation; j.applied=d[i].appliedGeneration;
            j.sample={}; j.sample.row=c.rows[i]; j.sample.layer=r.layer;
        }
        Dispatch(id,1); return true;
    }
    bool PollPrepare(uint32_t id) {
        auto& c=contexts_[id];
        if (c.phase==4) return true;
        if (!Done(id)) return false;
        c.response.duNs=Ns(c.begin);
        auto* offsets=reinterpret_cast<uint32_t*>(c.reply+kOffsetsOffset); offsets[0]=0;
        for (uint32_t i=0;i<c.request.batch;++i) {
            auto& j=jobs_[id*16+i]; const auto& s=j.sample;
            c.profile.classifyMaxNs=std::max(c.profile.classifyMaxNs,s.classify);
            c.profile.classifySumNs+=s.classify;
            c.profile.allocateMaxNs=std::max(c.profile.allocateMaxNs,s.allocate);
            c.profile.prepareMaxNs=std::max(c.profile.prepareMaxNs,s.prepare);
            c.profile.topkCopyMaxNs=std::max(c.profile.topkCopyMaxNs,s.copy);
            if (j.status!=sorted_du::Status::Ok)
                c.response.status=j.status==sorted_du::Status::NoVictim ? NO_VICTIM : BAD_STATE;
            offsets[i+1]=offsets[i]+j.state->missCount();
            j.offset=offsets[i]; j.records=reinterpret_cast<Install*>(c.reply+kRecordsOffset)+offsets[i];
            j.payload=c.reply+kPayloadOffset+uint64_t(offsets[i])*kTokenBytes;
        }
        c.response.missCount=offsets[c.request.batch]; c.phase=4; return true;
    }
    void StartGather(uint32_t id,uint32_t begin,uint32_t end) {
        auto& c=contexts_[id];
        for (uint32_t i=0;i<c.request.batch;++i) {
            auto& j=jobs_[id*16+i]; j.rangeBegin=begin; j.rangeEnd=end;
        }
        Dispatch(id,2);
    }
    bool PollGather(uint32_t id) {
        auto& c=contexts_[id]; if (!Done(id)) return false;
        c.response.gatherNs+=Ns(c.begin); c.phase=4; return true;
    }
    void StartCommit(uint32_t id) { Dispatch(id,3); }
    bool PollCommit(uint32_t id) {
        auto& c=contexts_[id]; if (!Done(id)) return false;
        c.profile.indexUpdateNs=Ns(c.begin);
        for (uint32_t i=0;i<c.request.batch;++i) {
            const auto& j=jobs_[id*16+i]; const auto& s=j.sample;
            if (j.status!=sorted_du::Status::Ok) throw std::runtime_error("DU commit failed");
            c.profile.indexUpdateMaxNs=std::max(c.profile.indexUpdateMaxNs,s.commit);
            c.profile.indexUpdateSumNs+=s.commit;
            c.profile.compactMaxNs=std::max(c.profile.compactMaxNs,s.detail[0]);
            c.profile.ownersMaxNs=std::max(c.profile.ownersMaxNs,s.detail[1]);
            c.profile.finalizeMaxNs=std::max(c.profile.finalizeMaxNs,s.detail[2]);
        }
        c.phase=4; return true;
    }
    void Finish(uint32_t id) {
        auto& c=contexts_[id];
        if (c.locked) for (uint32_t i=0;i<c.request.batch;++i)
            busy_[uint64_t(c.request.layer)*init_.requests+c.rows[i]]=0;
        c.active=false; c.locked=false;
    }
    // CPU 兼容测试包装；网络使用以上非阻塞阶段接口。
    Response Process(const Request& r,const Descriptor* d,const int32_t* topk,uint8_t* reply) {
        if (!Start(0,r,d,topk,reply)) { Response out{}; out.status=BAD_STATE; return out; }
        while (!PollPrepare(0)) {}
        if (response(0).status) { const auto out=response(0); Finish(0); return out; }
        StartGather(0,0,response(0).missCount); while (!PollGather(0)) {}
        return response(0);
    }
    bool CommitIndexUpdate(uint64_t generation) {
        if (!active(0) || generation!=request(0).generation) return false;
        StartCommit(0); while (!PollCommit(0)) {} Finish(0); return true;
    }
private:
    static constexpr uint32_t kCapacity=4*2048;
    struct Context {
        bool active=false,locked=false;
        uint32_t phase=0,rows[16]{}; uint64_t epoch=0;
        Request request{}; Response response{}; Profile profile{};
        uint8_t* reply=nullptr; Clock::time_point begin{};
    };
    struct alignas(128) Job {
        std::atomic<uint64_t> submitted{0},completed{0};
        uint32_t phase=0,offset=0,rangeBegin=0,rangeEnd=0;
        uint64_t generation=0,applied=0;
        sorted_du::State* state=nullptr;
        const int32_t* topk=nullptr; Install* records=nullptr; uint8_t* payload=nullptr;
        Sample sample{}; sorted_du::Status status=sorted_du::Status::Ok;
        alignas(64) int32_t localTopk[kCapacity];
    };
    void Stop() {
        stop_.store(true,std::memory_order_release);
        for (auto& w:workers_) if (w.joinable()) w.join();
    }
    void InitState(size_t i,const std::vector<int32_t>& owners) {
        std::vector<int32_t> slots(owners.begin()+i*init_.slots,owners.begin()+(i+1)*init_.slots);
        states_[i].reset(new sorted_du::State(init_.sourceCapacity,slots,options_.optimized,options_.classify));
    }
    uint8_t* Token(uint32_t l,uint32_t r,uint32_t t) {
        const uint64_t page=(uint64_t(l)*init_.requests+r)*(init_.sourceCapacity/kPageTokens)+t/kPageTokens;
        return pageBases_[page]+(t%kPageTokens)*kTokenBytes;
    }
    void Dispatch(uint32_t id,uint32_t phase) {
        auto& c=contexts_[id]; c.phase=phase; c.begin=Clock::now(); c.epoch=++epoch_;
        for (uint32_t i=0;i<c.request.batch;++i) {
            auto& j=jobs_[id*16+i]; j.phase=phase; j.submitted.store(c.epoch,std::memory_order_release);
        }
    }
    bool Done(uint32_t id) const {
        const auto& c=contexts_[id];
        for (uint32_t i=0;i<c.request.batch;++i)
            if (jobs_[id*16+i].completed.load(std::memory_order_acquire)!=c.epoch) return false;
        return true;
    }
    void Worker(uint32_t worker) {
        while (!stop_.load(std::memory_order_acquire)) {
            for (uint32_t i=worker;i<options_.concurrency*16;i+=workersCount_) {
                auto& j=jobs_[i]; const uint64_t epoch=j.submitted.load(std::memory_order_acquire);
                if (epoch==j.completed.load(std::memory_order_relaxed)) continue;
                auto& s=j.sample;
                if (j.phase==1) {
                    j.status=j.applied==j.state->committed() ? sorted_du::Status::Ok : sorted_du::Status::BadGeneration;
                    if (j.status==sorted_du::Status::Ok) {
                        const auto start=Clock::now(); const int32_t* input=j.topk;
                        if (options_.copyTopk) {
                            std::memcpy(j.localTopk,input,sizeof(j.localTopk)); s.copy=Ns(start); input=j.localTopk;
                        }
                        j.status=j.state->PrepareUpdate(input,j.generation,&s.classify,&s.allocate,
                            options_.classifyDetail ? s.classifyPhases : nullptr); s.prepare=Ns(start);
                    }
                } else if (j.phase==2) {
                    const auto* miss=j.state->misses();
                    const uint32_t begin=j.rangeBegin>j.offset ? j.rangeBegin-j.offset : 0;
                    const uint32_t end=std::min(j.state->missCount(),j.rangeEnd>j.offset ? j.rangeEnd-j.offset : 0);
                    for (uint32_t m=begin;m<end;++m) {
                        j.records[m]={miss[m].token,miss[m].slot,j.state->owners()[miss[m].slot]};
                        if (options_.allocateKv) std::memcpy(j.payload+uint64_t(m)*kTokenBytes,
                            Token(s.layer,s.row,miss[m].token),kTokenBytes);
                    }
                } else {
                    const auto start=Clock::now();
                    j.status=j.state->CommitIndexUpdate(j.generation,options_.commitDetail ? s.detail : nullptr);
                    s.commit=Ns(start);
                }
                j.completed.store(epoch,std::memory_order_release);
            }
        }
    }
    Init init_; ExecutionOptions options_; uint32_t workersCount_=0;
    std::vector<uint8_t> backing_,busy_;
    std::vector<uint8_t*> pageBases_;
    std::vector<std::unique_ptr<sorted_du::State>> states_;
    std::array<Context,2> contexts_;
    std::array<Job,32> jobs_;
    std::array<std::thread,32> workers_;
    std::atomic<bool> stop_{false},initFailed_{false};
    std::atomic<uint32_t> initialized_{0}; uint64_t epoch_=0;
};
} // namespace remote_du
