// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sorted_du.h"
#include "cpu_placement.h"
#include "du_merge_sibling.h"
#include "remote_du_pages.h"
#include "remote_kv_store.h"
#include "du_index_workspace.h"
#include "du_slow_io.h"
#include "shared_gather.h"
#include "../aiv_urma/remote_du_protocol.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <map>
#include <stdexcept>
#include <thread>
#if defined(__x86_64__) && defined(__SSE2__)
#include <emmintrin.h>
#endif
namespace remote_du {
struct ExecutionOptions {
    uint32_t concurrency=1,workers=0;
    bool classifyTiming=false,classifyDetail=false,validateTopk=false;
    bool prefetchNext=true;
    uint32_t replySegments=1;
    bool slowIo=false;
    // default不复制索引；normal与l3使用相同的固定双槽工作区。
    std::string indexMemory="default",l3Device="/dev/hisi_soc_cache_mgmt";
    std::string profileDir="";
    uint32_t profilePort=19090,profileWorker=0;
    // DU_AND_GATHER/GATHER_ONLY共用；0恢复按请求job。原reply内填充，无bounce copy。
    uint32_t gatherPipelineBytes=512*1024;
    std::shared_ptr<SharedGather> sharedGather={};
    // 仅由 SDMA 回包路径开启。普通内存和其他传输后端沿用原有复制方式。
    bool streamingGather=false;
};
// 默认无计时；可选 Classify 只有两次读时钟，不恢复内部阶段或其它算法。
// 控制面校验分配形状；热路径信任 LIS 输入，只保留所有权及完成同步。
class Session {
public:
    static bool ValidInit(const Init& i) {
        return (i.version==kVersion || i.version==kSharedVersion || i.version==kSelectionVersion ||
            i.version==kDeferredSelectionVersion) && i.requests>0 && i.requests<=32 &&
            i.batch>0 && i.batch<=i.requests && i.layers>0 && i.layers<=128 &&
            i.sourceCapacity>=8192 && i.sourceCapacity<=(1U<<18) && i.sourceCapacity%128==0 &&
            i.slots>=kTopk && i.slots<=i.sourceCapacity && i.slots%128==0 && i.tailTokens==256;
    }
    Session(const Init& init,const std::vector<int32_t>& owners,
        const std::vector<uint32_t>& cpus={},ExecutionOptions options={},const std::vector<uint32_t>& siblingCpus={},
        std::shared_ptr<const PageSource> source={},std::vector<uint32_t> stateLayerMap={},
        int32_t* probeIndex=nullptr,size_t probeIndexElements=0)
        : init_(init),options_(options),source_(std::move(source)),stateLayerMap_(std::move(stateLayerMap)) {
        if (!ValidInit(init) ||
            options.concurrency<1 || options.concurrency>2 || options.replySegments<1 || options.replySegments>2 ||
            (options.gatherPipelineBytes && (options.gatherPipelineBytes<512*1024 ||
                options.gatherPipelineBytes>64*1024*1024)))
            throw std::invalid_argument("invalid remote DU configuration");
        if(options_.sharedGather) {
            if(!options_.gatherPipelineBytes || !source_ || !source_->mapping)
                throw std::invalid_argument("shared Gather requires Store mapping and --du-pipeline-mib > 0");
            options_.sharedGather->Attach(source_->mapping->path(),source_->mapping->bytes());
        }
        if((init.reserved&~(kInitReserved|kInitDirectPut|kInitGroupGather|kInitResidentBlocks|kInitFirstSharedScatter)) ||
            ((init.reserved&kInitFirstSharedScatter) && !(init.reserved&kInitResidentBlocks)) ||
            ((init.reserved&kInitResidentBlocks) && (!(init.reserved&kInitDirectPut) ||
                !(init.reserved&kInitGroupGather) || !options.gatherPipelineBytes)) ||
            ((init.reserved&kInitGroupGather) && init.version!=kSelectionVersion && init.version!=kDeferredSelectionVersion) ||
            ((init.reserved&kInitDirectPut) && !(init.reserved&kInitReserved)) ||
            ((init.reserved&kInitReserved) && (!source_ ||
                (init.version!=kSelectionVersion && init.version!=kDeferredSelectionVersion))) ||
            (init.version==kDeferredSelectionVersion && !(init.reserved&kInitDirectPut)))
            throw std::invalid_argument("RESERVE/direct PUT requires an explicit selection Store source");
        if(options.indexMemory!="default" && options.indexMemory!="normal" && options.indexMemory!="l3")
            throw std::invalid_argument("DU index memory must be default, normal or l3");
        if(probeIndex && options.indexMemory!="default")
            throw std::invalid_argument("external probe index cannot combine with production workspace");
        if (stateLayerMap_.empty()) {
            stateLayerMap_.resize(init.layers);
            for (uint32_t l=0;l<init.layers;++l) stateLayerMap_[l]=l;
        }
        if (stateLayerMap_.size()!=init.layers)
            throw std::invalid_argument("DU state layer map shape mismatch");
        const auto groups=*std::max_element(stateLayerMap_.begin(),stateLayerMap_.end())+1;
        if (!groups || groups>init.layers || owners.size()!=uint64_t(groups)*init.requests*init.slots)
            throw std::invalid_argument("DU initial group residency shape mismatch");
        busy_.resize(uint64_t(groups)*init.requests);
        if (probeIndex && probeIndexElements < busy_.size()*init.sourceCapacity)
            throw std::invalid_argument("probe index arena too small");
        if (init.version!=kSelectionVersion && init.version!=kDeferredSelectionVersion && (init.version==kSharedVersion)!=bool(source_))
            throw std::invalid_argument("shared/fixture source mismatch");
        if (source_ && (source_->layers!=init.layers || source_->rows!=init.requests || source_->capacity!=init.sourceCapacity ||
            source_->handles.size()!=init.requests || source_->versions.size()!=init.requests || source_->boundTokens.size()!=init.requests ||
            source_->offsets.size()!=source_->bases.size() ||
            source_->bases.size()!=uint64_t(init.layers)*init.requests*(init.sourceCapacity/kPageTokens)))
            throw std::invalid_argument("BIND source shape mismatch");
        if(source_) {
            std::vector<uint8_t> seen(init.sourceCapacity);
            for(uint32_t l=0;l<groups;++l) for(uint32_t r=0;r<init.requests;++r) {
                const bool unbound=(init.reserved&kInitReserved) && !source_->handles[r] &&
                    !source_->versions[r] && !source_->boundTokens[r];
                if(!unbound && (!source_->handles[r] || !source_->versions[r] || source_->boundTokens[r]<kTopk ||
                    source_->boundTokens[r]>init.sourceCapacity || source_->boundTokens[r]%kPageTokens)
                    ) throw std::invalid_argument("BIND invalid handle/version/D_bound");
                std::fill(seen.begin(),seen.end(),0);
                for(uint32_t s=0;s<init.slots;++s) {
                    const auto token=owners[(uint64_t(l)*init.requests+r)*init.slots+s];
                    if(token==-1) continue;
                    if(uint32_t(token)>=source_->boundTokens[r] || seen[token])
                        throw std::invalid_argument("invalid/duplicate initial residency");
                    seen[token]=1;
                }
            }
        }
        localEnds_.resize(init.requests);
        workersCount_=options.workers ? options.workers : std::min(init.batch,kMaxGroup)*options.concurrency;
        if (!workersCount_ || workersCount_>options.concurrency*16 || (!cpus.empty() && cpus.size()<workersCount_))
            throw std::invalid_argument("need one CPU per active DU worker");
        CheckCpuList(cpus);
        if(!options.profileDir.empty()) {
            if(options.profileWorker>=workersCount_) throw std::invalid_argument("ROI worker exceeds active workers");
            profile_.reset(new roi::Capture(options.profileDir,options.profilePort,options.profileWorker));
        }
        const auto placement=ResolveSiblingCpus(cpus,siblingCpus,workersCount_);
        for (size_t i=0;i<busy_.size();++i)
            states_.emplace_back(new sorted_du::State(
                {owners.begin()+i*init.slots,owners.begin()+(i+1)*init.slots},init.sourceCapacity,
                probeIndex ? probeIndex+i*init.sourceCapacity : nullptr));
        if(options.indexMemory!="default") {
            if(options.indexMemory=="l3" && cpus.empty())
                throw std::invalid_argument("L3 index workspace requires explicit primary CPU placement");
            indexGates_.reset(new IndexGate[busy_.size()]);
            uint64_t allocated=0;
            // 同一LLC中的job合并为一次mmap，避免每请求一个锁区消耗驱动region配额。
            std::map<std::string,std::vector<uint32_t>> domains;
            for(uint32_t c=0;c<options.concurrency;++c)
                for(uint32_t b=0;b<std::min(init.batch,kMaxGroup);++b) {
                    const auto job=c*16+b,worker=job%workersCount_;
                    const int cpu=cpus.empty() ? -1 : int(cpus[worker]);
                    const auto llc=cpu<0 ? std::string("unbound") : LlcCpus(uint32_t(cpu));
                    if(options.indexMemory=="l3" && llc=="unknown")
                        throw std::runtime_error("cannot determine LLC for index workspace allocation");
                    domains[llc].push_back(job);
                }
            for(const auto& domain:domains) {
                const int cpu=cpus.empty() ? -1 : int(cpus[domain.second.front()%workersCount_]);
                auto arena=std::make_unique<host_probe::Memory>();
                const uint64_t perJob=uint64_t(init.sourceCapacity)*2;
                arena->AllocateOnCpu(domain.second.size()*perJob*sizeof(int32_t),
                    options.indexMemory=="l3",options.l3Device,cpu);
                allocated+=arena->bytes();
                std::printf("DU_INDEX_WORKSPACE cpu=%d llc=%s memory=%s jobs=%zu bytes=%zu va=%p\n",
                    cpu,domain.first.c_str(),options.indexMemory.c_str(),domain.second.size(),arena->bytes(),arena->data());
                for(size_t j=0;j<domain.second.size();++j)
                    indexWorkspaces_[domain.second[j]].reset(new IndexWorkspace(init.sourceCapacity,
                        static_cast<int32_t*>(arena->data())+j*perJob));
                indexArenas_.push_back(std::move(arena));
            }
            std::printf("DU_INDEX_WORKSPACE_TOTAL bytes=%llu capacity=%u buffers_per_job=2 state_groups=%u\n",
                static_cast<unsigned long long>(allocated),init.sourceCapacity,groups);
            std::fflush(stdout);
        }
        pageBases_.resize(uint64_t(init.layers)*init.requests*(init.sourceCapacity/kPageTokens));
        if(init.reserved&kInitFirstSharedScatter)
            for(auto& j:jobs_) j.plan.scatterEntries.resize(sorted_du::kCapacity);
        if (source_) pageBases_=source_->bases;
        else {
            backing_.resize(uint64_t(init.layers)*init.requests*init.sourceCapacity*kTokenBytes);
            for (uint64_t p=0;p<pageBases_.size();++p) pageBases_[p]=backing_.data()+p*kPageTokens*kTokenBytes;
            for (uint32_t l=0;l<init.layers;++l) for (uint32_t r=0;r<init.requests;++r)
                for (uint32_t t=0;t<init.sourceCapacity;++t)
                    FillToken(backing_.data()+((uint64_t(l)*init.requests+r)*init.sourceCapacity+t)*kTokenBytes,r,l,t,init.seed);
        }
        try {
            for (uint32_t w=0;w<workersCount_;++w)
                siblings_[w].reset(new MergeSibling(placement.empty() ? -1 : int(placement[w]),w,options_.classifyDetail,&stepGate_,
                    profile_ && profile_->worker()==w ? &profile_->helper:nullptr));
            for (uint32_t w=0;w<workersCount_;++w)
                workers_[w]=std::thread([this,w,&cpus] {
                    try { BindAndReport("du",w,cpus.empty() ? -1 : int(cpus[w])); }
                    catch (const std::exception& e) {
                        std::fprintf(stderr,"REMOTE_DU worker init failed: %s\n",e.what()); initFailed_.store(true);
                    }
                    if(profile_ && profile_->worker()==w) profile_->main.Register();
                    initialized_.fetch_add(1,std::memory_order_release);
                    if(options_.slowIo) RunWorker<true>(w);
                    else RunWorker<false>(w);
                });
            while (initialized_.load(std::memory_order_acquire)!=workersCount_) {}
            if (initFailed_) throw std::runtime_error("DU affinity/initialization failed");
            if(profile_) {
                for(const auto& s:states_) {
                    profile_->Region("state_merge",s.get(),sizeof(*s));
                    profile_->Region("token_slot",s->index(),init.sourceCapacity*sizeof(int32_t));
                    profile_->Region("owners",s->owners().data(),init.slots*sizeof(int32_t));
                    profile_->Region("misses",s->misses(),sorted_du::kCapacity*sizeof(sorted_du::Entry));
                }
                for(const auto& a:indexArenas_) profile_->Region("index_workspace",a->data(),a->bytes());
                for(uint32_t i=profile_->worker();i<options.concurrency*16;i+=workersCount_)
                    profile_->Region("miss_plan",&jobs_[i].plan,sizeof(jobs_[i].plan));
                if(options_.sharedGather) options_.sharedGather->Regions([this](const char* name,const void* base,size_t bytes) {
                    profile_->Region(name,base,bytes);
                });
                profile_->Start();
            }
        } catch (...) { Stop(); throw; }
    }
    ~Session() { Stop(); }
    Session(const Session&)=delete;
    const Init& config() const { return init_; }
    void ProfileRegion(const char* name,const void* base,size_t bytes) {
        if(profile_) profile_->Region(name,base,bytes);
    }
    uint32_t concurrency() const { return options_.concurrency; }
    bool validateTopk() const { return options_.validateTopk; }
    bool prefetchNext() const { return options_.prefetchNext; }
    uint32_t replySegments() const { return options_.replySegments; }
    // 固定MiB优先；关闭流水时恢复原1/2段策略，0表示整包。
    uint32_t payloadChunkTokens(uint32_t id) const {
        if(PipelineGather()) return options_.gatherPipelineBytes/kTokenBytes;
        return options_.replySegments==2 ? (contexts_[id].response.missCount+1)/2 : 0;
    }
    // poll owner设置；下一次phase发布时才传给worker，不修改正在运行的Job。
    void SetNextStatePrefetch(uint32_t id,uint32_t layer) { contexts_[id].prefetchLayer=layer; }
    const Response& response(uint32_t c) const { return contexts_[c].response; }
    const Request& request(uint32_t c) const { return contexts_[c].request; }
    bool active(uint32_t c) const { return contexts_[c].active; }
    bool copyOnly(uint32_t c) const { return contexts_[c].copyOnly; }
    bool residentPayload(uint32_t c) const {
        return (init_.reserved&kInitResidentBlocks) &&
            (!(init_.reserved&kInitFirstSharedScatter) || copyOnly(c));
    }
    uint32_t payloadLayer(uint32_t c) const { return jobs_[c*16].layer; }
    uint32_t requestRow(uint32_t c,uint32_t b) const { return contexts_[c].rows[b]; }
    bool slowIoEnabled() const { return options_.slowIo; }
    // 仅在PollGather成功之后读取；沿用Job completed的release/acquire发布。
    GatherTiming gatherTiming(uint32_t id) const {
        auto result=contexts_[id].gather;
        if(!result.dispatch) return result;
        if(options_.sharedGather) return options_.sharedGather->Timing(id,result);
        result.begin=UINT64_MAX;
        const bool pipeline=PipelineGather();
        const uint32_t count=pipeline ? workersCount_:contexts_[id].request.batch;
        for(uint32_t b=0;b<count;++b) {
            const auto& t=pipeline ? gatherJobs_[id][b].gather:jobs_[id*16+b].gather;
            result.begin=std::min(result.begin,t.begin);
            result.workerMaxNs=std::max(result.workerMaxNs,t.end-t.begin);
            result.startDelayMaxNs=std::max(result.startDelayMaxNs,t.begin-result.dispatch);
            if(t.end>result.end) {
                result.end=t.end; result.lastBegin=t.begin;
                result.lastWorker=pipeline ? b:(id*16+b)%workersCount_;
                result.lastRequest=pipeline ? gatherJobs_[id][b].lastRequest:b;
                result.lastRow=contexts_[id].rows[result.lastRequest];
            }
        }
        return result;
    }
    // 仅poll线程调用；TCP通知可晚于数据面到达。没有通知时维持原忙轮询。
    void BeginStep(const StepBegin& step) {
        if(step.reserved || step.groups>2 || (!step.epoch)!=(!step.groups) ||
            (step.groups && (step.groups>(init_.batch+15)/16 || !step.finalGeneration[0] ||
                (step.groups==2 && step.finalGeneration[1]<=step.finalGeneration[0]))) ||
            (step.groups<2 && step.finalGeneration[1]) || (!step.groups && step.finalGeneration[0]))
            throw std::invalid_argument("invalid STEP_BEGIN boundary");
        if(options_.sharedGather) return; // 空闲端口仍需帮助peer，不能按本端口step把workers停掉。
        if(!step.epoch) {
            if(parkingEnabled_ || seenGeneration_[0] || seenGeneration_[1]) return;
        } else if(parkingEnabled_ && step.epoch<=step_.epoch) return;
        if(!parkingEnabled_) std::fprintf(stderr,"REMOTE_DU_WORKER_PARKING enabled=1\n");
        parkingEnabled_=true; step_=step;
        stepGate_.Wake();
        TryParkWorkers(); // 通知到达时整步可能已经完成，不必等下一条命令。
    }
    bool workersParked() const { return stepGate_.parked(); }
    // Finish发生在最终reply CQE和POST_REPLY之后，不依赖worker parking或NPU APPLIED。
    bool RepliesFinished(uint64_t firstFinal,uint32_t groups) const {
        if(!firstFinal || !groups || groups>(init_.batch+15)/16 || groups>2) return false;
        for(uint32_t g=0;g<groups;++g) if(finishedGeneration_[g]<firstFinal+g) return false;
        return true;
    }
    uint32_t LastPayloadLayer() const { return init_.layers-1; }
    uint32_t sleepingThreads() const { return stepGate_.waiting(); }
    std::shared_ptr<const PageSource> source() const { return source_; }
    uint32_t LocalEnd(uint32_t row) const { return localEnds_[row] ? localEnds_[row]:source_->boundTokens[row]; }
    // 仅poll owner在接收完整v2 PUT后设置，目录不切换；必须是每row下一页、覆盖全部层。
    void StageSource(const std::vector<remote_store::PutTarget>& targets) {
        if(init_.version!=kDeferredSelectionVersion || !source_ ||
            std::any_of(localEnds_.begin(),localEnds_.end(),[](uint32_t x){return x!=0;}))
            throw std::invalid_argument("one deferred PUT batch per source required");
        std::array<uint32_t,32> counts{};
        std::array<uint8_t,128*32> seen{};
        for(const auto& t:targets) {
            const auto it=std::find(source_->handles.begin(),source_->handles.end(),t.handle);
            if(!t.handle || it==source_->handles.end() || t.layer>=init_.layers)
                throw std::invalid_argument("deferred PUT request/layer mismatch");
            const uint32_t row=uint32_t(it-source_->handles.begin());
            if(t.page!=source_->boundTokens[row]/128 || seen[t.layer*init_.requests+row]++)
                throw std::invalid_argument("deferred PUT must contain each next page exactly once per layer");
            ++counts[row];
        }
        for(uint32_t r=0;r<init_.requests;++r) if(counts[r] && counts[r]!=init_.layers)
            throw std::invalid_argument("deferred PUT must cover all configured layers for each row");
        for(uint32_t r=0;r<init_.requests;++r) if(counts[r]) localEnds_[r]=source_->boundTokens[r]+128;
    }
    void DiscardStagedSource() { std::fill(localEnds_.begin(),localEnds_.end(),0); }
    bool Quiescent(const std::vector<uint64_t>& applied) const {
        if(applied.size()!=states_.size()) return false;
        for(size_t s=0;s<states_.size();++s)
            if(busy_[s] || states_[s]->committed()!=applied[s]) return false;
        return true;
    }
    void ReleaseSource(const std::vector<uint64_t>& applied) {
        if(!Quiescent(applied)) throw std::runtime_error("DRAIN requires completed/APPLIED rows");
        std::fill(pageBases_.begin(),pageBases_.end(),nullptr); source_.reset();
    }
    // 只能在本组 Prepare/Gather Done(acquire) 后读取，下一次 Start 前复制。
    uint64_t classifyNs(uint32_t c,uint32_t i) const { return jobs_[c*16+i].classify; }
    bool classifyDetailEnabled() const { return options_.classifyDetail; }
    const ClassifyDetail& classifyDetailNs(uint32_t c,uint32_t i) const { return jobs_[c*16+i].detail; }
    bool indexWorkspaceEnabled() const { return options_.indexMemory!="default"; }
    const std::array<uint64_t,3>& indexWorkspaceNs(uint32_t c,uint32_t i) const { return jobs_[c*16+i].indexTimes; }
    bool indexWorkspaceHit(uint32_t c,uint32_t i) const { return jobs_[c*16+i].indexHit; }
    const std::vector<int32_t>& owners(uint32_t layer,uint32_t row) const
    { return states_[StateIndex(layer,row)]->owners(); }
    // 仅控制面静止点调用。调用者先完成 NPU 消费；不能以 Pool 回包 CQE 代替 APPLIED。
    // 新快照预构建成功后才整体切换；不清空现有 residency，不重启 worker。
    void RefreshSource(std::shared_ptr<const PageSource> next,const std::vector<uint64_t>& applied) {
        if(!source_ || !next || next->store!=source_->store || next->handles.size()!=source_->handles.size() ||
            next->layers!=init_.layers || next->rows!=init_.requests || next->capacity!=init_.sourceCapacity ||
            next->bases.size()!=pageBases_.size() || next->offsets.size()!=pageBases_.size() ||
            next->versions.size()!=init_.requests || next->boundTokens.size()!=init_.requests ||
            applied.size()!=states_.size()) throw std::invalid_argument("REFRESH binding shape/identity mismatch");
        for(size_t s=0;s<states_.size();++s)
            if(busy_[s] || states_[s]->committed()!=applied[s]) throw std::runtime_error("REFRESH requires drained/APPLIED rows");
        for(uint32_t row=0;row<init_.requests;++row) {
            if(source_->handles[row] && next->handles[row]!=source_->handles[row])
                throw std::invalid_argument("REFRESH changed bound request");
            if(next->versions[row]<source_->versions[row] || next->boundTokens[row]<source_->boundTokens[row])
                throw std::invalid_argument("REFRESH cannot move backwards");
            for(uint32_t l=0;l<init_.layers;++l) for(uint32_t p=0;p<source_->boundTokens[row]/kPageTokens;++p) {
                const auto i=(uint64_t(l)*init_.requests+row)*(init_.sourceCapacity/kPageTokens)+p;
                if(next->offsets[i]!=source_->offsets[i]) throw std::invalid_argument("REFRESH changed immutable page");
            }
        }
        std::copy(next->bases.begin(),next->bases.end(),pageBases_.begin()); source_=std::move(next);
    }
    // 单poll owner、旧计划已APPLIED后原位追加；不复制L*R*C目录，不访问其它连接。
    void AppendSource(const std::vector<remote_store::PutTarget>& targets,
        const std::vector<remote_store::PageRef>& refs,const std::vector<remote_store::Done>& done,
        const std::vector<uint64_t>& applied) {
        if(!(init_.reserved&kInitDirectPut) || !source_ || !source_->mapping || !Quiescent(applied) ||
            targets.size()!=refs.size() || done.size()!=init_.requests)
            throw std::invalid_argument("append PUT pages requires direct source and quiescent rows");
        auto next=std::const_pointer_cast<PageSource>(source_); // 本模式由单poll持有原始可写PageSource。
        for(size_t i=0;i<targets.size();++i) {
            const auto& t=targets[i]; const auto& ref=refs[i];
            auto row=std::find(next->handles.begin(),next->handles.end(),t.handle);
            if(row==next->handles.end()) throw std::invalid_argument("PUT request not initially DU-bound");
            const uint64_t r=row-next->handles.begin();
            const uint64_t index=(uint64_t(t.layer)*init_.requests+r)*(init_.sourceCapacity/kPageTokens)+t.page;
            if(t.layer>=init_.layers || t.page>=init_.sourceCapacity/kPageTokens || ref.region!=1 ||
                ref.offset>next->mapping->bytes() || remote_store::kPageBytes>next->mapping->bytes()-ref.offset ||
                next->bases[index]) throw std::invalid_argument("PUT append changed an existing/invalid page");
        }
        for(uint32_t r=0;r<init_.requests;++r)
            if(done[r].handle!=next->handles[r] || done[r].version<next->versions[r] ||
                uint64_t(done[r].pages)*128<next->boundTokens[r])
                throw std::invalid_argument("PUT append watermark moved backwards");
        for(size_t i=0;i<targets.size();++i) {
            const auto& t=targets[i];
            const uint64_t r=std::find(next->handles.begin(),next->handles.end(),t.handle)-next->handles.begin();
            const uint64_t index=(uint64_t(t.layer)*init_.requests+r)*(init_.sourceCapacity/kPageTokens)+t.page;
            next->offsets[index]=refs[i].offset;
            next->bases[index]=next->mapping->data()+refs[i].offset; pageBases_[index]=next->bases[index];
        }
        for(uint32_t r=0;r<init_.requests;++r) {
            next->versions[r]=done[r].version; next->boundTokens[r]=done[r].pages*128;
        }
        DiscardStagedSource();
    }

    bool Start(uint32_t id,const Request& r,const Descriptor* d,const int32_t* topk,uint8_t* reply,
        uint32_t payloadLayer=UINT32_MAX,const std::array<uint32_t,4>* lengths=nullptr) {
        if (r.version!=init_.version)
            throw std::invalid_argument("Remote DU command protocol mismatch");
        if (id>=options_.concurrency || r.group>=2 || !r.batch || r.batch>std::min(init_.batch,kMaxGroup) || r.layer>=init_.layers)
            throw std::invalid_argument("Remote DU command shape mismatch");
        if (payloadLayer==UINT32_MAX) payloadLayer=r.layer;
        if (payloadLayer>=init_.layers) throw std::invalid_argument("DU payload layer out of range");
        auto& c=contexts_[id];
        if (c.active) return false;
        for (uint32_t i=0;i<r.batch;++i) {
            if(!d[i].requestHandle || d[i].requestHandle>init_.requests)
                throw std::invalid_argument("DU row out of range");
            const size_t state=StateIndex(r.layer,uint32_t(d[i].requestHandle-1));
            // APPLIED 和 busy 是复用/消费同步，不是 TopK 边界检查。
            if (busy_[state] || states_[state]->committed()!=d[i].appliedGeneration) return false;
        }
        c=Context{}; c.active=true; c.request=r; c.reply=reply; c.response.generation=r.generation;
        c.response.version=kVersion;
        for (uint32_t i=0;i<r.batch;++i) {
            const uint32_t row=uint32_t(d[i].requestHandle-1);
            const size_t state=StateIndex(r.layer,row);
            busy_[state]=1; c.rows[i]=row;
            auto& j=jobs_[id*16+i];
            j.state=states_[state].get(); j.topk=topk+i*4*kTopk;
            j.bounded=lengths!=nullptr;
            if(lengths) j.lengths=lengths[i];
            j.stateId=state; j.indexTimes={}; j.indexHit=false;
            j.generation=r.generation; j.row=row; j.layer=payloadLayer; j.copyOnly=false;
        }
        CommandAccepted(r); Dispatch(id,1); return true;
    }
    bool Start(uint32_t id,const Request& r,const DescriptorV4* descriptors,const int32_t* topk,uint8_t* reply,
        uint32_t payloadLayer=UINT32_MAX) {
        if (!source_ || r.version!=kSharedVersion || !r.batch || r.batch>kMaxGroup)
            throw std::invalid_argument("invalid shared DU command");
        Descriptor decoded[kMaxGroup]{};
        for(uint32_t i=0;i<r.batch;++i) {
            const auto& d=descriptors[i];
            if(d.row>=init_.requests || d.requestHandle!=source_->handles[d.row] ||
                d.kvVersion!=source_->versions[d.row]) throw std::invalid_argument("DU row/handle/version not bound");
            for(uint32_t j=0;j<i;++j) if(descriptors[j].row==d.row) throw std::invalid_argument("duplicate DU row");
            if(options_.validateTopk)
                for(uint32_t t=0;t<kQueries*kTopk;++t)
                    if(uint32_t(topk[uint64_t(i)*kQueries*kTopk+t])>=source_->boundTokens[d.row])
                        throw std::invalid_argument("DU token exceeds D_bound");
            decoded[i].requestHandle=d.row+1; decoded[i].appliedGeneration=d.appliedGeneration;
        }
        return Start(id,r,decoded,topk,reply,payloadLayer);
    }
    // 只消费已经冻结的 records/routes，不触碰 State/TopK，也不占用 DU busy 位。
    // snapshot 在全部 worker 结束之前不可变，调用方负责页源及计划的生命周期。
    bool StartFrozen(uint32_t id,const Request& r,const uint32_t* rows,
        const uint8_t* snapshot,uint8_t* reply) {
        if (id>=options_.concurrency || r.group>=2 || !r.batch || r.batch>std::min(init_.batch,kMaxGroup) || r.layer>=init_.layers)
            throw std::invalid_argument("GATHER_ONLY command shape mismatch");
        auto& c=contexts_[id];
        if (c.active) return false;
        c=Context{}; c.active=true; c.copyOnly=true; c.request=r; c.reply=reply;
        std::memcpy(&c.response,snapshot,sizeof(Response));
        c.response.generation=r.generation; c.response.duNs=0; c.response.gatherNs=0;
        c.timeIo=options_.slowIo && SlowIoCount(c.response.missCount);
        const auto metadataBegin=c.timeIo ? IoNow():0;
        std::memcpy(reply,snapshot,c.response.metadataBytes);
        if(c.timeIo) c.gather.metadataNs=IoNow()-metadataBegin;
        const auto* offsets=reinterpret_cast<const uint32_t*>(snapshot+kOffsetsOffset);
        for (uint32_t i=0;i<r.batch;++i) {
            c.rows[i]=rows[i];
            auto& j=jobs_[id*16+i];
            j.copyOnly=true; j.row=rows[i]; j.layer=r.layer; j.classify=0; j.detail={};
            j.timeIo=c.timeIo;
            j.indexTimes={}; j.indexHit=false;
            j.copyCount=offsets[i+1]-offsets[i];
            j.copyRecords=reinterpret_cast<const Install*>(snapshot+kRecordsOffset)+offsets[i];
            j.payload=reply+kPayloadOffset+uint64_t(offsets[i])*kTokenBytes;
        }
        CommandAccepted(r); return true;
    }
    bool PollPrepare(uint32_t id) {
        if (contexts_[id].copyOnly) return true;
        if (!Done(id)) return false;
        auto& c=contexts_[id];
        for(uint32_t i=0;i<c.request.batch;++i) if(jobs_[id*16+i].error)
            throw std::runtime_error("DU union exceeds configured HBM slots; cannot allocate victims");
        auto* offsets=reinterpret_cast<uint32_t*>(c.reply+kOffsetsOffset); offsets[0]=0;
        auto* queryOffsets=reinterpret_cast<uint32_t*>(c.reply+kPlanOffsetsOffset);
        uint32_t routeCount=0;
        c.response.reserved[0]=0;
        c.response.reserved[1]=residentPayload(id) ? kResidentBlocksCapability:0;
        for (uint32_t i=0;i<c.request.batch;++i) {
            auto& j=jobs_[id*16+i];
            offsets[i+1]=offsets[i]+JobCount(j);
            c.response.reserved[0]+=j.state->logicalMissCount();
            j.records=reinterpret_cast<Install*>(c.reply+kRecordsOffset)+offsets[i];
            j.payload=c.reply+kPayloadOffset+uint64_t(offsets[i])*kTokenBytes;
            queryOffsets[i*5]=routeCount;
            for (uint32_t q=0;q<4;++q) {
                routeCount+=j.plan.counts[q]; queryOffsets[i*5+q+1]=routeCount;
            }
        }
        c.response.missCount=offsets[c.request.batch];
        c.response.routeCount=routeCount;
        c.response.routesOffset=uint32_t(Align64(kRecordsOffset+uint64_t(c.response.missCount)*sizeof(Install)));
        c.response.metadataBytes=uint32_t(Align64(c.response.routesOffset+uint64_t(routeCount)*4));
        for (uint32_t i=0;i<c.request.batch;++i)
            jobs_[id*16+i].packedRoutes=reinterpret_cast<uint32_t*>(c.reply+c.response.routesOffset)+queryOffsets[i*5];
        return true;
    }
    // S1最终CQE后、State提交前转换；不进入首包关键路径，不重新DU/分配slot。
    // 后续层复用原StartFrozen/Gather：records包含hit重传，routes指向相同目标slot。
    void FreezeResidentMetadata(uint32_t id,uint8_t* output) const {
        const auto& c=contexts_[id];
        if(!(init_.reserved&kInitFirstSharedScatter) || c.copyOnly)
            throw std::logic_error("resident snapshot requires the first mixed payload");
        Response header=c.response;
        header.reserved[1]=kResidentBlocksCapability;
        auto* offsets=reinterpret_cast<uint32_t*>(output+kOffsetsOffset); offsets[0]=0;
        auto* records=reinterpret_cast<Install*>(output+kRecordsOffset);
        std::memcpy(output+kPlanOffsetsOffset,c.reply+kPlanOffsetsOffset,c.request.batch*5*4);
        for(uint32_t b=0;b<c.request.batch;++b) {
            const auto& j=jobs_[id*16+b];
            offsets[b+1]=offsets[b]+j.state->missCount();
            for(uint32_t m=0;m<j.state->missCount();++m) {
                const auto e=j.state->misses()[m];
                records[offsets[b]+m]={e.token,e.slot,j.state->owners()[e.slot]};
            }
        }
        header.missCount=offsets[c.request.batch];
        header.routesOffset=uint32_t(Align64(kRecordsOffset+uint64_t(header.missCount)*sizeof(Install)));
        header.metadataBytes=uint32_t(Align64(header.routesOffset+uint64_t(header.routeCount)*4));
        auto* routes=reinterpret_cast<uint32_t*>(output+header.routesOffset);
        for(uint32_t b=0;b<c.request.batch;++b) {
            const auto& plan=jobs_[id*16+b].plan;
            for(uint32_t q=0;q<4;++q) for(uint32_t k=0;k<plan.counts[q];++k)
                *routes++=uint32_t(plan.scatterEntries[plan.routes[q][k]&~kInstallBit].slot);
        }
        std::memcpy(output,&header,sizeof(header));
    }
    void StartGather(uint32_t id,uint32_t nextPayloadLayer=UINT32_MAX) {
        if(options_.sharedGather) {
            auto& c=contexts_[id];
            if(c.reply!=options_.sharedGather->reply()+id*kReplyStride)
                throw std::invalid_argument("shared Gather reply is not the registered shared arena");
            if(c.timeIo) c.gather.dispatch=IoNow();
            auto payloadRequest=c.request; payloadRequest.layer=jobs_[id*16].layer;
            options_.sharedGather->Begin(id,payloadRequest,c.copyOnly,c.response.missCount,
                payloadChunkTokens(id),reinterpret_cast<const uint32_t*>(c.reply+kOffsetsOffset),c.rows,c.timeIo);
            Dispatch(id,2); // 请求owner只生成冻结records/routes/文件offset，不在poll逐token组包。
            return;
        }
        if(PipelineGather()) {
            auto& c=contexts_[id]; c.epoch=++epoch_;
            c.nextPayloadLayer=CanStreamGather(c.reply) && nextPayloadLayer<init_.layers
                ? nextPayloadLayer : UINT32_MAX;
            if(c.timeIo) c.gather.dispatch=IoNow();
            for(uint32_t w=0;w<workersCount_;++w) {
                auto& j=gatherJobs_[id][w];
                j.gather={}; j.lastRequest=0;
                j.chunksReady.store(0,std::memory_order_relaxed);
                j.submitted.store(c.epoch,std::memory_order_release);
            }
            return;
        }
        if (options_.replySegments==2) {
            const auto& c=contexts_[id];
            const auto* offsets=reinterpret_cast<const uint32_t*>(c.reply+kOffsetsOffset);
            const uint32_t split=(c.response.missCount+1)/2;
            for(uint32_t b=0;b<c.request.batch;++b) {
                auto& j=jobs_[id*16+b];
                j.gatherCut=split<=offsets[b] ? 0 : std::min(split,offsets[b+1])-offsets[b];
                j.gathered.store(0,std::memory_order_relaxed);
            }
        }
        Dispatch(id,2);
    }
    // offset/count为全组payload中的token区间；新流水检查全部worker，原路径检查覆盖的请求。
    bool PayloadReady(uint32_t id,uint32_t begin,uint32_t count) const {
        const auto& c=contexts_[id];
        if(options_.sharedGather) {
            if(!Done(id)) return false;
            options_.sharedGather->Publish(id);
            return options_.sharedGather->Ready(id,begin,count);
        }
        if(PipelineGather()) {
            const auto tokens=payloadChunkTokens(id);
            const auto needed=(begin+count+tokens-1)/tokens;
            for(uint32_t w=0;w<workersCount_;++w)
                if(gatherJobs_[id][w].chunksReady.load(std::memory_order_acquire)<needed) return false;
            return true;
        }
        const auto* offsets=reinterpret_cast<const uint32_t*>(c.reply+kOffsetsOffset);
        const uint32_t end=begin+count;
        for(uint32_t b=0;b<c.request.batch;++b) {
            if(offsets[b]>=end || offsets[b+1]<=begin) continue;
            const uint32_t needed=std::min(end,offsets[b+1])-offsets[b];
            if(jobs_[id*16+b].gathered.load(std::memory_order_acquire)<needed) return false;
        }
        return true;
    }
    bool PollGather(uint32_t id) {
        if(options_.sharedGather) {
            if(!PayloadReady(id,0,contexts_[id].response.missCount)) return false;
        } else if(PipelineGather()) {
            for(uint32_t w=0;w<workersCount_;++w)
                if(gatherJobs_[id][w].completed.load(std::memory_order_acquire)!=contexts_[id].epoch) return false;
        } else if(!Done(id)) return false;
        auto& c=contexts_[id];
        if(c.timeIo && !c.gather.ready) c.gather.ready=IoNow();
        return true;
    }
    // phase 3 为 POST_REPLY：仅由 poll 在最终 CQE 后发布，合并 commit 与预测性预取。
    // GATHER_ONLY 没有 commit，但末层仍可能有下一 selection group 的预取。
    void StartCommit(uint32_t id) { if (NeedsPostReply(id)) Dispatch(id,3); }
    bool PollCommit(uint32_t id) const { return !NeedsPostReply(id) || Done(id); }
    void Finish(uint32_t id) {
        auto& c=contexts_[id];
        if (!c.copyOnly) for (uint32_t i=0;i<c.request.batch;++i)
            busy_[StateIndex(c.request.layer,c.rows[i])]=0;
        c.active=false;
        finishedGeneration_[c.request.group]=std::max(finishedGeneration_[c.request.group],c.request.generation);
        TryParkWorkers();
    }
private:
    bool PipelineGather() const { return options_.gatherPipelineBytes!=0; }
    void CommandAccepted(const Request& r) {
        seenGeneration_[r.group]=std::max(seenGeneration_[r.group],r.generation);
        stepGate_.Wake(); // 真实命令先到时兜底；步内Wake只有原子读取。
    }
    void TryParkWorkers() {
        if(!parkingEnabled_) return;
        for(uint32_t c=0;c<options_.concurrency;++c) if(contexts_[c].active) return;
        for(uint32_t g=0;g<2;++g) {
            const auto target=step_.finalGeneration[g];
            const auto upper=step_.groups ? step_.finalGeneration[step_.groups-1] : 0;
            if(seenGeneration_[g]>(g<step_.groups ? target : upper) ||
                (g<step_.groups && finishedGeneration_[g]!=target)) return;
        }
        stepGate_.Park();
    }
    bool NeedsPostReply(uint32_t id) const {
        const auto& c=contexts_[id];
        return !c.copyOnly || c.prefetchLayer!=UINT32_MAX;
    }
    struct alignas(128) IndexGate { std::mutex mutex; };
    struct Context {
        bool active=false,copyOnly=false;
        bool timeIo=false;
        GatherTiming gather;
        uint32_t prefetchLayer=UINT32_MAX;
        uint32_t nextPayloadLayer=UINT32_MAX; // 同一 Miss 计划的下一层 KV，与 DU 状态预取相互独立。
        uint32_t rows[16]{}; uint64_t epoch=0;
        Request request{}; Response response{}; uint8_t* reply=nullptr;
    };
    struct alignas(128) Job {
        std::atomic<uint64_t> submitted{0},completed{0};
        std::atomic<uint32_t> gathered{0};
        uint32_t gatherCut=0;
        uint32_t phase=0,row=0,layer=0; uint64_t generation=0;
        sorted_du::State* state=nullptr;
        sorted_du::State* prefetchState=nullptr;
        size_t stateId=0,prefetchStateId=0;
        std::array<uint64_t,3> indexTimes{}; // load(含命中检查)、prefetch、commit/writeback。
        bool indexHit=false;
        const int32_t* topk=nullptr; Install* records=nullptr; uint8_t* payload=nullptr;
        uint64_t classify=0;
        ClassifyDetail detail{};
        uint32_t error=0;
        bool copyOnly=false;
        bool bounded=false;
        std::array<uint32_t,4> lengths{};
        bool timeIo=false;
        GatherSpan gather;
        uint32_t copyCount=0;
        const Install* copyRecords=nullptr;
        sorted_du::MissPlan plan;
        uint32_t* packedRoutes=nullptr;
    };
    uint32_t JobCount(const Job& j) const {
        if(j.copyOnly) return j.copyCount;
        return (init_.reserved&kInitFirstSharedScatter) ? j.state->logicalMissCount():j.state->missCount();
    }
    const sorted_du::Entry* JobEntries(const Job& j) const {
        return (init_.reserved&kInitFirstSharedScatter) ? j.plan.scatterEntries.data():j.state->misses();
    }
    // 每context/worker独占进度cache line；poll只发布epoch，worker只发布段进度及最终Done。
    // 不按token竞争fetch_add，不在worker之间设置逐段barrier。
    struct alignas(128) GatherJob {
        std::atomic<uint64_t> submitted{0},completed{0};
        std::atomic<uint32_t> chunksReady{0};
        GatherSpan gather;
        uint32_t lastRequest=0;
    };
    void Stop() {
        stop_.store(true,std::memory_order_release);
        stepGate_.Wake();
        for (auto& w:workers_) if (w.joinable()) w.join();
        if(options_.sharedGather) options_.sharedGather->Print(workersCount_);
        // 主线程可能仍在 Wait；必须先让主线程完成，再结束 helper。
        for (auto& sibling:siblings_) sibling.reset();
        if(profile_) profile_->Finish();
    }
    const uint8_t* Token(uint32_t l,uint32_t r,uint32_t t) {
        const uint64_t page=(uint64_t(l)*init_.requests+r)*(init_.sourceCapacity/kPageTokens)+t/kPageTokens;
        return pageBases_[page]+(t%kPageTokens)*kTokenBytes;
    }
    size_t StateIndex(uint32_t layer,uint32_t row) const {
        return uint64_t(stateLayerMap_[layer])*init_.requests+row;
    }
    void Dispatch(uint32_t id,uint32_t phase) {
        auto& c=contexts_[id]; c.epoch=++epoch_;
        if(c.timeIo && phase==2) c.gather.dispatch=IoNow();
        for (uint32_t i=0;i<c.request.batch;++i) {
            auto& j=jobs_[id*16+i]; j.phase=phase;
            j.prefetchStateId=c.prefetchLayer==UINT32_MAX ? 0 : StateIndex(c.prefetchLayer,c.rows[i]);
            j.prefetchState=c.prefetchLayer==UINT32_MAX ? nullptr :
                states_[j.prefetchStateId].get();
            j.submitted.store(c.epoch,std::memory_order_release);
        }
    }
    bool Done(uint32_t id) const {
        const auto& c=contexts_[id];
        for (uint32_t i=0;i<c.request.batch;++i)
            if (jobs_[id*16+i].completed.load(std::memory_order_acquire)!=c.epoch) return false;
        return true;
    }
    void ClassifyUnion(Job& j,uint32_t worker) {
        auto* p=Profile(worker);
        roi::Scope scope(p,roi::CLASSIFY_UNION);
        const auto* lengths=j.bounded ? j.lengths.data():nullptr;
        auto& sibling=*siblings_[worker]; sibling.Submit(*j.state,j.topk,j.plan,0,p ? &p->current:nullptr,lengths);
        const uint32_t na=j.state->MergeQueries(j.topk,0,j.plan,lengths);
        uint32_t nb;
        { roi::Scope wait(p,roi::HELPER_WAIT); nb=sibling.Wait(); }
        j.state->ClassifyMerged(na,nb,j.plan);
        if(p) p->current.ioCount=j.state->missCount();
    }
    void ClassifyUnionDetailed(Job& j,uint32_t worker) {
        auto* p=Profile(worker);
        roi::Scope scope(p,roi::CLASSIFY_UNION);
        auto& sibling=*siblings_[worker];
        const auto t0=ClassifyNow();
        const auto* lengths=j.bounded ? j.lengths.data():nullptr;
        sibling.Submit(*j.state,j.topk,j.plan,t0,p ? &p->current:nullptr,lengths);
        const auto t1=ClassifyNow();
        const uint32_t na=j.state->MergeQueries(j.topk,0,j.plan,lengths);
        const auto t2=ClassifyNow();
        uint32_t nb;
        { roi::Scope wait(p,roi::HELPER_WAIT); nb=sibling.Wait(); }
        const auto t3=ClassifyNow();
        j.state->ClassifyMerged(na,nb,j.plan);
        if(p) p->current.ioCount=j.state->missCount();
        const auto t4=ClassifyNow();
        j.classify=t4-t0;
        j.detail={t1-t0,t2-t1,t3-t2,t4-t3,sibling.startDelayNs(),sibling.mergeNs()};
    }
    /// 每个 Token 的起点相差 kTokenBytes，首地址和步长都要满足流式写入的对齐要求。
    bool CanStreamGather(const uint8_t* reply) const {
#if defined(__x86_64__) && defined(__SSE2__)
        constexpr size_t alignment=kTokenBytes%16==0 ? 16 : 8;
        return options_.streamingGather && kTokenBytes%alignment==0 &&
               reinterpret_cast<uintptr_t>(reply+kPayloadOffset)%alignment==0;
#else
        (void)reply;
        return false;
#endif
    }

#if defined(__x86_64__) && defined(__SSE2__)
    /// 源地址允许非对齐。用 8 B 非临时写入处理边界，避免与相邻 Token 交叠。
    static void StreamGatherWord(uint8_t* dst,const uint8_t* src) {
        long long word;
        std::memcpy(&word,src,sizeof(word));
        _mm_stream_si64(reinterpret_cast<long long*>(dst),word);
    }
#endif

    /// 锁页输出由设备接着读取，流式写入可减少 CPU 缓存占用。
    template<bool Streaming>
    static void CopyGatherToken(uint8_t* dst,const uint8_t* src) {
#if defined(__x86_64__) && defined(__SSE2__)
        if constexpr(Streaming) {
            // 360 B 步长使目标地址交替落在 16 B 边界和边界后 8 B。
            // 将单独的 8 B 放在头部或尾部，保证中间的向量写入全部对齐。
            uint32_t pos=0;
            if constexpr(kTokenBytes%16==8) {
                if(reinterpret_cast<uintptr_t>(dst)%16!=0) {
                    StreamGatherWord(dst,src);
                    pos=8;
                }
            }
            for(;pos+16<=kTokenBytes;pos+=16) {
                const auto data=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+pos));
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst+pos),data);
            }
            if constexpr(kTokenBytes%16==8) {
                if(pos<kTokenBytes) StreamGatherWord(dst+pos,src+pos);
            }
            return;
        }
#endif
        std::memcpy(dst,src,kTokenBytes);
    }

    // 同一选择组的各层可以复用同一组 Token 编号，但每层必须通过自己的页表定位 KV。
    // 仅提供 CPU 缓存提示，不写回包，也不改变分段就绪条件。
    static void PrefetchToken(const uint8_t* src) {
#if defined(__x86_64__) && defined(__SSE2__)
        constexpr uint32_t line=64;
        for(uint32_t offset=0;offset<kTokenBytes;offset+=line)
            _mm_prefetch(reinterpret_cast<const char*>(src+offset),_MM_HINT_T1);
        // 非整缓存行步长时，Token 尾部可能跨入下一条缓存行。
        if constexpr(kTokenBytes%line)
            _mm_prefetch(reinterpret_cast<const char*>(src+kTokenBytes-1),_MM_HINT_T1);
#else
        (void)src;
#endif
    }

    // 当前层最后一段已可提交。按下一层首段的 Worker 分工，只预取各自的开头，
    // 避免整层预取挤占当前层带宽。请求边界由当前计划的 offsets 给出。
    void PrefetchNextPayload(uint32_t id,uint32_t worker,const uint32_t* offsets) {
        const auto& c=contexts_[id];
        constexpr uint32_t maxTokens=128;
        const auto count=std::min(payloadChunkTokens(id),c.response.missCount);
        const uint32_t begin=uint64_t(count)*worker/workersCount_;
        const uint32_t end=std::min<uint32_t>(uint64_t(count)*(worker+1)/workersCount_,begin+maxTokens);
        uint32_t b=0;
        for(uint32_t pos=begin;pos<end;++pos) {
            while(offsets[b+1]<=pos) ++b;
            const auto& j=jobs_[id*kMaxGroup+b];
            const auto m=pos-offsets[b];
            const auto token=c.copyOnly ? j.copyRecords[m].token : JobEntries(j)[m].token;
            PrefetchToken(Token(c.nextPayloadLayer,j.row,token));
        }
    }

    template<bool CopyOnly,bool Streaming=false>
    void GatherRange(const Job& j,uint32_t begin,uint32_t end) {
        const auto* entries=CopyOnly ? nullptr:JobEntries(j);
        // DU 首层生成安装记录，后继层只读冻结记录。每个源地址只解析一次。
        const auto resolve=[&](uint32_t m) {
            uint32_t token;
            if constexpr(CopyOnly) token=uint32_t(j.copyRecords[m].token);
            else {
                const auto miss=entries[m]; token=miss.token;
                j.records[m]={miss.token,miss.slot,j.state->owners()[miss.slot]};
            }
            return Token(j.layer,j.row,token);
        };
        if constexpr(Streaming) {
            // 在当前请求和 Worker 区间内向前看，首尾不足一个窗口时只访问有效 Token。
            constexpr uint32_t distance=8;
            const uint8_t* pending[distance];
            for(uint32_t m=begin;m<std::min(end,begin+distance);++m) {
                pending[m%distance]=resolve(m);
                PrefetchToken(pending[m%distance]);
            }
            for(uint32_t m=begin;m<end;++m) {
                const auto* src=pending[m%distance];
                if(m+distance<end) {
                    pending[m%distance]=resolve(m+distance);
                    PrefetchToken(pending[m%distance]);
                }
                CopyGatherToken<true>(j.payload+uint64_t(m)*kTokenBytes,src);
            }
        } else {
            for(uint32_t m=begin;m<end;++m)
                CopyGatherToken<false>(j.payload+uint64_t(m)*kTokenBytes,resolve(m));
        }
    }
    template<bool CopyOnly>
    void PrepareSharedGather(uint32_t id,const Job& j) {
        const uint32_t count=JobCount(j);
        const auto* entries=CopyOnly ? nullptr:JobEntries(j);
        const auto& c=contexts_[id];
        const auto base=uint32_t((j.payload-c.reply-kPayloadOffset)/kTokenBytes);
        auto* offsets=options_.sharedGather->sources(id)+base;
        for(uint32_t m=0;m<count;++m) {
            uint32_t token;
            if constexpr(CopyOnly) token=uint32_t(j.copyRecords[m].token);
            else {
                const auto miss=entries[m]; token=miss.token;
                j.records[m]={miss.token,miss.slot,j.state->owners()[miss.slot]};
            }
            const uint64_t page=(uint64_t(j.layer)*init_.requests+j.row)*(init_.sourceCapacity/kPageTokens)+token/kPageTokens;
            offsets[m]=source_->offsets[page]+uint64_t(token%kPageTokens)*kTokenBytes;
        }
    }
    template<bool CopyOnly>
    void GatherPayload(Job& j) {
        const uint32_t count=JobCount(j);
        if(options_.replySegments==1) { GatherRange<CopyOnly>(j,0,count); return; }
        GatherRange<CopyOnly>(j,0,j.gatherCut);
        if(j.gatherCut) j.gathered.store(j.gatherCut,std::memory_order_release);
        GatherRange<CopyOnly>(j,j.gatherCut,count);
        if(count>j.gatherCut) j.gathered.store(count,std::memory_order_release);
        // 发布后不再修改对应payload；最终CQE前整份reply保持占用。
    }
    static void PackRoutes(const Job& j) {
        auto* routes=j.packedRoutes;
        for(uint32_t q=0;q<4;++q) {
            std::memcpy(routes,j.plan.routes[q].data(),j.plan.counts[q]*4);
            routes+=j.plan.counts[q];
        }
    }
    template<bool TimeIo>
    void RunWorker(uint32_t worker) {
        if(options_.classifyDetail) Worker<true,true,TimeIo>(worker);
        else if(options_.classifyTiming) Worker<true,false,TimeIo>(worker);
        else Worker<false,false,TimeIo>(worker);
    }
    template<bool TimeIo>
    void GatherPipelineChunk(uint32_t id,uint32_t worker,roi::Buffer* profile) {
        auto& progress=gatherJobs_[id][worker];
        const auto epoch=progress.submitted.load(std::memory_order_acquire);
        if(epoch==progress.completed.load(std::memory_order_relaxed)) return;
        const auto& c=contexts_[id];
        const auto chunk=progress.chunksReady.load(std::memory_order_relaxed);
        if(!c.copyOnly && !chunk) {
            // 沿用Prepare的请求owner，只打包一次routes，不按payload段重复。
            // 首段所有worker发布进度后routes也已全部就绪；零miss命令的routes为空。
            const uint32_t first=(worker+workersCount_-(id*16)%workersCount_)%workersCount_;
            for(uint32_t b=first;b<c.request.batch;b+=workersCount_) PackRoutes(jobs_[id*16+b]);
        }
        const uint32_t tokens=options_.gatherPipelineBytes/kTokenBytes;
        const uint32_t base=chunk*tokens;
        const uint32_t size=std::min(tokens,c.response.missCount-base);
        const uint32_t begin=base+uint64_t(size)*worker/workersCount_;
        const uint32_t end=base+uint64_t(size)*(worker+1)/workersCount_;
        if constexpr(TimeIo) if(c.timeIo && !chunk) progress.gather.begin=IoNow();
        const auto* offsets=reinterpret_cast<const uint32_t*>(c.reply+kOffsetsOffset);
        if(begin<end) {
            const bool streaming=CanStreamGather(c.reply);
            // 每worker子区间最多先定位一次请求；随后只在跨请求边界时前进。
            uint32_t b=uint32_t(std::upper_bound(offsets,offsets+c.request.batch+1,begin)-offsets)-1;
            for(uint32_t pos=begin;pos<end;) {
                const auto& j=jobs_[id*16+b];
                const uint32_t stop=std::min(end,offsets[b+1]);
                if(profile) profile->current={c.request.generation,j.layer,c.request.group,j.row,stop-pos,uint32_t(c.copyOnly)};
                {
                    roi::Scope scope(profile,roi::GATHER);
                    // DU的records和payload按相同互斥token区间生成；State只读至最终CQE后commit。
                    // 分支在请求子区间外，不增加逐token判断。GATHER_ONLY继续只读冻结records。
                    const auto first=pos-offsets[b],last=stop-offsets[b];
                    if(streaming) {
                        if(c.copyOnly) GatherRange<true,true>(j,first,last);
                        else GatherRange<false,true>(j,first,last);
                    } else {
                        if(c.copyOnly) GatherRange<true>(j,first,last);
                        else GatherRange<false>(j,first,last);
                    }
                }
                if constexpr(TimeIo) if(c.timeIo) progress.lastRequest=b;
                pos=stop;
                do { ++b; } while(b<c.request.batch && offsets[b+1]==pos);
            }
#if defined(__x86_64__) && defined(__SSE2__)
            // 每个 Worker 写完自己的分段后只做一次屏障。release 不能替代非临时写入的
            // SFENCE，必须保证数据先于 chunksReady 可见，避免 DMA 读到尚未写完的 KV。
            if(streaming) _mm_sfence();
#endif
        }
        if constexpr(TimeIo) if(c.timeIo) progress.gather.end=IoNow();
        // release后该段子区间只读；poll acquire全部worker后才允许提交DMA。
        progress.chunksReady.store(chunk+1,std::memory_order_release);
        if(base+size==c.response.missCount) {
            // 先允许提交尾段 H2D，预取结束后才归还任务，确保页表与 Miss 计划仍有效。
            if(c.nextPayloadLayer!=UINT32_MAX) PrefetchNextPayload(id,worker,offsets);
            progress.completed.store(epoch,std::memory_order_release);
        }
        // 每次只做一段，返回主扫描以交替推进其它context及POST_REPLY。
    }
    template<bool TimeClassify,bool Detail,bool TimeIo>
    void Worker(uint32_t worker) {
        auto* profile=Profile(worker);
        uint32_t sharedCursor=worker;
        while (!stop_.load(std::memory_order_acquire)) {
            stepGate_.WaitIfParked();
            if(stop_.load(std::memory_order_acquire)) break;
            for (uint32_t i=worker;i<options_.concurrency*16;i+=workersCount_) {
                auto& j=jobs_[i]; const uint64_t epoch=j.submitted.load(std::memory_order_acquire);
                if (epoch==j.completed.load(std::memory_order_relaxed)) continue;
                if(profile) {
                    const auto& r=contexts_[i/16].request;
                    profile->current={r.generation,j.layer,r.group,j.row,
                        j.phase==1 ? 0 : JobCount(j),uint32_t(j.copyOnly)};
                }
                auto* workspace=indexWorkspaces_[i].get();
                if (j.phase==3) {
                    roi::Scope scope(profile,roi::COMMIT_PREFETCH);
                    if (!j.copyOnly) {
                        if(workspace) {
                            const auto start=TimeClassify ? ClassifyNow() : 0;
                            workspace->Commit(*j.state,indexGates_[j.stateId].mutex,j.generation);
                            if constexpr(TimeClassify) j.indexTimes[2]=ClassifyNow()-start;
                        } else j.state->CommitIndexUpdate(j.generation);
                    }
                    if(j.prefetchState) {
                        j.prefetchState->PrefetchMetadata();
                        if(workspace) {
                            workspace->Prefetch(*j.prefetchState,indexGates_[j.prefetchStateId].mutex,TimeClassify);
                            j.indexTimes[1]+=workspace->TakePrefetchNs();
                        }
                    }
                } else if (j.copyOnly) {
                    if(options_.sharedGather) PrepareSharedGather<true>(i/16,j);
                    else {
                        roi::Scope scope(profile,roi::GATHER);
                        if constexpr(TimeIo) if(j.timeIo) j.gather.begin=IoNow();
                        GatherPayload<true>(j);
                        if constexpr(TimeIo) if(j.timeIo) j.gather.end=IoNow();
                    }
                } else if (j.phase==1) {
                    roi::Scope scope(profile,roi::FULL_PREPARE);
                    j.error=0;
                    if(workspace) {
                        const auto start=TimeClassify ? ClassifyNow() : 0;
                        j.indexHit=workspace->Activate(*j.state,indexGates_[j.stateId].mutex);
                        if constexpr(TimeClassify) j.indexTimes[0]=ClassifyNow()-start;
                    }
                    if constexpr (Detail) ClassifyUnionDetailed(j,worker);
                    else if constexpr (TimeClassify) {
                        using Clock=std::chrono::steady_clock;
                        const auto start=Clock::now();
                        ClassifyUnion(j,worker);
                        const auto end=Clock::now();
                        j.classify=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
                    } else ClassifyUnion(j,worker);
                    if(workspace) j.state->SetLookupIndex(nullptr); // helper Wait已完成。
                    if(j.state->hitCount()+j.state->missCount()>init_.slots) j.error=NO_VICTIM;
                    else if(init_.reserved&kInitResidentBlocks)
                        j.state->AllocateMissBlocks(j.plan,bool(init_.reserved&kInitFirstSharedScatter));
                    else j.state->AllocateMissSlots();
                }
                else if (j.phase==2) {
                    PackRoutes(j);
                    if(options_.sharedGather) PrepareSharedGather<false>(i/16,j);
                    else { roi::Scope scope(profile,roi::GATHER); GatherPayload<false>(j); }
                }
                // Done 后立即回到任务扫描；不得在 gather Done 后偷跑大块预加载，
                // 否则会与本组尚未完成的 worker / 正在读取回包的 DMA 争带宽。
                j.completed.store(epoch,std::memory_order_release);
            }
            if(options_.sharedGather) options_.sharedGather->Work(worker,sharedCursor,profile);
            else if(options_.gatherPipelineBytes)
                for(uint32_t id=0;id<options_.concurrency;++id) GatherPipelineChunk<TimeIo>(id,worker,profile);
        }
    }
    Init init_; ExecutionOptions options_; uint32_t workersCount_=0;
    roi::Buffer* Profile(uint32_t worker) { return profile_ && profile_->worker()==worker ? &profile_->main:nullptr; }
    std::unique_ptr<roi::Capture> profile_;
    std::vector<uint8_t> backing_,busy_;
    std::vector<const uint8_t*> pageBases_;
    std::shared_ptr<const PageSource> source_;
    std::vector<uint32_t> stateLayerMap_;
    std::vector<uint32_t> localEnds_;
    std::vector<std::unique_ptr<sorted_du::State>> states_;
    std::unique_ptr<IndexGate[]> indexGates_;
    std::vector<std::unique_ptr<host_probe::Memory>> indexArenas_;
    std::array<std::unique_ptr<IndexWorkspace>,32> indexWorkspaces_;
    std::array<Context,2> contexts_;
    std::array<Job,32> jobs_;
    std::array<std::array<GatherJob,32>,2> gatherJobs_;
    StepGate stepGate_;
    bool parkingEnabled_=false;
    StepBegin step_{};
    std::array<uint64_t,2> seenGeneration_{},finishedGeneration_{};
    std::array<std::thread,32> workers_;
    std::array<std::unique_ptr<MergeSibling>,32> siblings_;
    std::atomic<bool> stop_{false},initFailed_{false};
    std::atomic<uint32_t> initialized_{0}; uint64_t epoch_=0;
};
} // namespace remote_du
