// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_du_pump.h"
#include "remote_transfer_plan.h"

namespace remote_du {
// Host 内部接口。v5网络适配先校验协商版本，再解码显式selection字段。
enum class SelectionOp : uint32_t { DU_AND_GATHER=1, GATHER_ONLY=2 };
struct SelectionCommand {
    SelectionOp op;
    TransferPlanKey plan;
    uint64_t transferGeneration;
    uint32_t payloadLayer,batch;
};
struct SelectionGroup {
    uint32_t sourceLayer;
    std::vector<uint32_t> payloadLayers;
};
inline std::vector<SelectionGroup> DecodeTopology(const Init& init,const SelectionTopology& topology) {
    if (!topology.groups || topology.groups>init.layers || topology.sourceLayers[0]!=0)
        throw std::invalid_argument("invalid selection topology");
    std::vector<SelectionGroup> result;
    for (uint32_t g=0;g<topology.groups;++g) {
        const auto begin=topology.sourceLayers[g];
        const auto end=g+1<topology.groups ? topology.sourceLayers[g+1] : init.layers;
        if (begin>=end || end>init.layers) throw std::invalid_argument("unordered selection topology");
        SelectionGroup group{begin,{}};
        for(uint32_t layer=begin+1;layer<end;++layer) group.payloadLayers.push_back(layer);
        result.push_back(std::move(group));
    }
    return result;
}

// 一个 poll owner 串行调用；worker 继续复用 Session 的常驻线程。
// 一组 residency、多层 KV；每个 SG/network group 最多一份在途不可变 plan。
// metadata 及状态均预分配，冻结只复制有效前缀，不保留临时 job/TopK 的指针。
// 本组件不直接发 URMA；SelectionPump 的 submit/completed 接入真实传输完成事件。
class SelectionSession {
public:
    SelectionSession(const Init& init,const std::vector<int32_t>& owners,
        std::vector<SelectionGroup> groups,uint32_t networkGroups=2,
        const std::vector<uint32_t>& cpus={},ExecutionOptions options={},
        const std::vector<uint32_t>& siblingCpus={},std::shared_ptr<const PageSource> source={})
        : groups_(std::move(groups)),networkGroups_(networkGroups),
          session_(init,owners,cpus,options,siblingCpus,std::move(source),StateMap(init,groups_)) {
        if (!networkGroups_ || networkGroups_>2) throw std::invalid_argument("invalid network group count");
        if(networkGroups_!=(init.batch+kMaxGroup-1)/kMaxGroup && groupGather())
            throw std::invalid_argument("group Gather requires fixed connection network-group count");
        for(const auto& g:groups_) if(groupGather() && g.payloadLayers.size()*networkGroups_>kRawUbCommandSlots)
            throw std::invalid_argument("selection group exceeds registered reply ring; increase ring capacity first");
        plans_.resize(groups_.size()*networkGroups_);
        for(auto& q:pending_) q.resize(groups_.size());
        rowPlans_.resize(groups_.size()*init.requests,nullptr);
        for (uint32_t g=0;g<groups_.size();++g) for (uint32_t n=0;n<networkGroups_;++n) {
            auto& p=plans_[g*networkGroups_+n];
            if (groups_[g].payloadLayers.empty()) continue;
            p.metadata.resize(kPayloadOffset);
            p.transfers.resize(groups_[g].payloadLayers.size());
        }
        // 只在初始化找下一有效组；跳过无远端消费者的full层，末组绕回首组。
        nextGroups_.resize(groups_.size(),UINT32_MAX);
        for (uint32_t g=0;g<groups_.size();++g)
            for (uint32_t offset=1;offset<=groups_.size();++offset) {
                const uint32_t next=(g+offset)%groups_.size();
                if (!groups_[next].payloadLayers.empty()) { nextGroups_[g]=next; break; }
            }
    }
    const Init& config() const { return session_.config(); }
    bool groupGather() const { return (config().reserved&kInitGroupGather)!=0; }
    const std::vector<uint32_t>& payloadLayers(uint32_t id) const {
        return groups_[contexts_[id].command.plan.selectionGroup].payloadLayers;
    }
    void ProfileRegion(const char* name,const void* base,size_t bytes) { session_.ProfileRegion(name,base,bytes); }
    uint32_t concurrency() const { return session_.concurrency(); }
    uint32_t replySegments() const { return session_.replySegments(); }
    uint32_t payloadChunkTokens(uint32_t id) const { return session_.payloadChunkTokens(id); }
    bool active(uint32_t id) const { return session_.active(id); }
    bool copyOnly(uint32_t id) const { return session_.copyOnly(id); }
    bool residentPayload(uint32_t id) const { return session_.residentPayload(id); }
    uint32_t payloadLayer(uint32_t id) const { return session_.payloadLayer(id); }
    uint32_t requestRow(uint32_t id,uint32_t b) const { return session_.requestRow(id,b); }
    bool slowIoEnabled() const { return session_.slowIoEnabled(); }
    GatherTiming gatherTiming(uint32_t id) const { return session_.gatherTiming(id); }
    void BeginStep(const StepBegin& step) { session_.BeginStep(step); }
    bool workersParked() const { return session_.workersParked(); }
    bool RepliesFinished(uint64_t firstFinal,uint32_t groups) const { return session_.RepliesFinished(firstFinal,groups); }
    uint32_t LastPayloadLayer() const {
        for(size_t g=groups_.size();g>0;--g)
            if(!groups_[g-1].payloadLayers.empty()) return groups_[g-1].payloadLayers.back();
        return UINT32_MAX;
    }
    uint32_t sleepingThreads() const { return session_.sleepingThreads(); }
    std::shared_ptr<const PageSource> source() const { return session_.source(); }
    void StageSource(const std::vector<remote_store::PutTarget>& targets) { session_.StageSource(targets); }
    void DiscardStagedSource() { session_.DiscardStagedSource(); }
    const Response& response(uint32_t id) const { return session_.response(id); }
    const Request& request(uint32_t id) const { return session_.request(id); }
    const std::vector<int32_t>& owners(uint32_t group,uint32_t row) const {
        return session_.owners(groups_.at(group).sourceLayer,row);
    }
    uint64_t classifyNs(uint32_t id,uint32_t row) const { return session_.classifyNs(id,row); }
    bool classifyDetailEnabled() const { return session_.classifyDetailEnabled(); }
    bool indexWorkspaceEnabled() const { return session_.indexWorkspaceEnabled(); }
    const std::array<uint64_t,3>& indexWorkspaceNs(uint32_t id,uint32_t row) const {
        return session_.indexWorkspaceNs(id,row);
    }
    bool indexWorkspaceHit(uint32_t id,uint32_t row) const { return session_.indexWorkspaceHit(id,row); }
    const ClassifyDetail& classifyDetailNs(uint32_t id,uint32_t row) const {
        return session_.classifyDetailNs(id,row);
    }

    // 显式旧连接在完整ScatterSFA后发GATHER_ONLY；新整组连接只接收Full DU。
    // 末层APPLIED在下轮DU或图外DRAIN携带；无需多发ACK WQE，也不靠时间推断完成。
    bool Start(uint32_t id,const Request& r,const DescriptorV4* d,const int32_t* topk,uint8_t* reply) {
        if((config().version!=kSelectionVersion && config().version!=kDeferredSelectionVersion) ||
            r.version!=config().version || r.mode!=kMode ||
            !r.generation || !r.batch || r.batch>kMaxGroup || r.group>=networkGroups_ || !d)
            throw std::invalid_argument("invalid v5 selection request");
        SelectionFields f{}; std::memcpy(&f,r.reserved,sizeof(f));
        const uint32_t period=((config().layers*networkGroups_+7)/8)*8;
        const uint64_t ordinal=(r.generation-1)%period;
        if(f.reserved || ordinal/networkGroups_!=r.layer || ordinal%networkGroups_!=r.group ||
            f.selectionGroup>=groups_.size()) throw std::invalid_argument("v5 generation/topology mismatch");
        SelectionCommand command{SelectionOp(f.operation),{f.selectionGroup,r.group,f.planGeneration},
            r.generation,r.layer,r.batch};
        const auto layer=LayerIndex(command.plan,r.layer);
        if(groupGather() && layer)
            throw std::invalid_argument("group Gather rejects per-layer GATHER_ONLY commands");
        const uint64_t expectedPlan=r.generation-layer*networkGroups_;
        if(f.planGeneration!=expectedPlan ||
            (layer==0 ? f.operation!=uint32_t(SelectionOperation::DuAndGather) || f.previousTransferGeneration!=0 :
                f.operation!=uint32_t(SelectionOperation::GatherOnly) ||
                f.previousTransferGeneration!=r.generation-networkGroups_) ||
            r.payloadBytes!=(layer==0 ? r.batch*kQueries*kTopk*4U : 0U))
            throw std::invalid_argument("invalid v5 plan/previous transfer");
        if(layer==0) {
            // 每个old plan的所有row都确认后才释放；允许同组batch行重排。
            for(uint32_t n=0;n<networkGroups_;++n) {
                auto& p=plans_[f.selectionGroup*networkGroups_+n];
                if(!p.active || p.applied) continue;
                bool confirmed=true;
                for(uint32_t b=0;b<p.batch;++b) {
                    bool found=false;
                    for(uint32_t j=0;j<r.batch;++j)
                        found|=d[j].row==p.rows[b] && d[j].appliedGeneration==p.generation;
                    confirmed&=found;
                }
                if(confirmed) ConfirmLast({f.selectionGroup,n,p.generation},p);
            }
        } else {
            auto& p=Lookup(command.plan);
            if(!p.transfers[layer-1].consumed)
                Consumed(command.plan,groups_[f.selectionGroup].payloadLayers[layer-1],f.previousTransferGeneration,0);
        }
        return Start(id,command,d,layer==0 ? topk : nullptr,reply);
    }
    // 全部后继工作由Full的DU创建；只等本地context/Host reply最终CQE，不等NPU逐层消费。
    // concurrency=1轮换G0/G1；concurrency=2沿用固定network-group context归属。
    bool StartNext(uint32_t id,uint8_t* reply) {
        if(!groupGather() || active(id)) return false;
        for(uint32_t i=0;i<networkGroups_;++i) {
            const uint32_t n=concurrency()==1 ? (nextNetwork_+i)%networkGroups_:id;
            if(pendingHead_[n]==pendingTail_[n]) {
                if(concurrency()!=1) break;
                continue;
            }
            const uint32_t g=pending_[n][pendingHead_[n]%groups_.size()];
            auto& p=plans_[g*networkGroups_+n];
            const size_t layer=p.nextLayer;
            if(!p.active || !p.frozen || p.failed || layer>=p.transfers.size())
                throw std::logic_error("invalid queued group Gather");
            const uint64_t gen=p.generation+layer*networkGroups_;
            Request r{}; r.version=config().version; r.mode=kMode; r.generation=gen;
            r.layer=groups_[g].payloadLayers[layer]; r.group=n; r.batch=p.batch;
            if(!session_.StartFrozen(id,r,p.rows.data(),p.metadata.data(),reply)) return false;
            ++pendingHead_[n]; nextNetwork_=(n+1)%networkGroups_;
            p.transfers[layer].generation=gen;
            contexts_[id]={{SelectionOp::GATHER_ONLY,{g,n,p.generation},gen,r.layer,r.batch},&p,layer,reply};
            if(session_.prefetchNext() && layer+1==p.transfers.size())
                session_.SetNextStatePrefetch(id,groups_[nextGroups_[g]].sourceLayer);
            return true;
        }
        return false;
    }
    bool Quiescent(const std::vector<uint64_t>& applied) {
        if(applied.size()!=uint64_t(config().layers)*config().requests) return false;
        for(uint32_t g=0;g<groups_.size();++g) for(uint32_t n=0;n<networkGroups_;++n) {
            auto& p=plans_[g*networkGroups_+n];
            if(!p.active || p.applied) continue;
            bool confirmed=true;
            for(uint32_t b=0;b<p.batch;++b)
                confirmed&=applied[uint64_t(groups_[g].sourceLayer)*config().requests+p.rows[b]]==p.generation;
            if(confirmed) ConfirmLast({g,n,p.generation},p);
        }
        for(const auto& p:plans_) if(p.active) return false;
        return session_.Quiescent(CompactApplied(applied));
    }
    void ReleaseSource(const std::vector<uint64_t>& applied) {
        if(!Quiescent(applied)) throw std::runtime_error("selection DRAIN before group APPLIED/CQE");
        session_.ReleaseSource(CompactApplied(applied));
    }
    void RefreshSource(std::shared_ptr<const PageSource> next,const std::vector<uint64_t>& applied) {
        if(!Quiescent(applied)) throw std::runtime_error("selection REFRESH before group APPLIED/CQE");
        session_.RefreshSource(std::move(next),CompactApplied(applied));
    }
    void AppendSource(const std::vector<remote_store::PutTarget>& targets,
        const std::vector<remote_store::PageRef>& refs,const std::vector<remote_store::Done>& done,
        const std::vector<uint64_t>& applied) {
        if(!Quiescent(applied)) throw std::runtime_error("PUT append before old selection plan APPLIED");
        session_.AppendSource(targets,refs,done,CompactApplied(applied));
    }

    // synthetic 使用 handle=row+1/version=0；Store 使用 BIND 的 handle/version。
    // appliedGeneration 仍逐 row 对应上轮 DU 的 plan generation，不是上一层 transfer。
    bool Start(uint32_t id,const SelectionCommand& cmd,const DescriptorV4* d,
        const int32_t* topk,uint8_t* reply) {
        if (id>=concurrency() || !cmd.batch || cmd.batch>kMaxGroup || !d || !reply ||
            !cmd.plan.generation || !cmd.transferGeneration)
            throw std::invalid_argument("invalid selection command");
        auto& p=Slot(cmd.plan);
        const size_t layer=LayerIndex(cmd.plan,cmd.payloadLayer);
        if (active(id)) return false;
        if (cmd.op!=SelectionOp::DU_AND_GATHER && cmd.op!=SelectionOp::GATHER_ONLY)
            throw std::invalid_argument("unknown selection operation");
        if(groupGather() && cmd.op!=SelectionOp::DU_AND_GATHER)
            throw std::invalid_argument("group Gather only accepts a Full DU command");
        Descriptor decoded[kMaxGroup]{};
        std::array<std::array<uint32_t,4>,kMaxGroup> lengths{};
        bool bounded=false;
        const auto source=session_.source();
        for (uint32_t b=0;b<cmd.batch;++b) {
            if (d[b].row>=config().requests) throw std::invalid_argument("selection row out of range");
            for (uint32_t j=0;j<b;++j)
                if (d[b].row==d[j].row) throw std::invalid_argument("duplicate selection row");
            if (d[b].requestHandle!=(source ? source->handles[d[b].row] : d[b].row+1) ||
                d[b].kvVersion!=(source ? source->versions[d[b].row] : 0))
                throw std::invalid_argument("selection row/handle/version mismatch");
            decoded[b].requestHandle=d[b].row+1;
            decoded[b].appliedGeneration=d[b].appliedGeneration;
        }
        Request r{};
        r.version=config().version; r.mode=kMode; r.generation=cmd.transferGeneration;
        r.batch=cmd.batch; r.group=cmd.plan.networkGroup; r.layer=cmd.payloadLayer;
        if (cmd.op==SelectionOp::DU_AND_GATHER) {
            if (layer!=0 || cmd.transferGeneration!=cmd.plan.generation || !topk)
                throw std::invalid_argument("DU_AND_GATHER must create plan and first payload together");
            if (p.active) return false;
            if (cmd.plan.generation<=p.generation) throw std::invalid_argument("stale selection plan generation");
            for (uint32_t b=0;b<cmd.batch;++b) {
                if (rowPlans_[RowIndex(cmd.plan.selectionGroup,d[b].row)]) return false;
                if (cmd.plan.generation<=d[b].appliedGeneration)
                    throw std::invalid_argument("selection generation must advance the row's applied generation");
                const uint32_t bound=source ? source->boundTokens[d[b].row] : config().sourceCapacity;
                uint32_t selectEnd=bound;
                lengths[b].fill(kTopk);
                if(config().version==kDeferredSelectionVersion) {
                    selectEnd=d[b].reserved;
                    if(selectEnd<bound || selectEnd>config().sourceCapacity || selectEnd%128 || selectEnd-bound>128)
                        throw std::invalid_argument("v6 D_select exceeds staged local page");
                    // PUT commit可在本轮PUT扫描后、GET扫描前才到；合法新增页等下一轮StageSource。
                    if(selectEnd>session_.LocalEnd(d[b].row)) return false;
                    if(selectEnd!=bound) {
                        bounded=true;
                        for(uint32_t q=0;q<4;++q) {
                            const auto* begin=topk+(b*4+q)*kTopk;
                            lengths[b][q]=std::lower_bound(begin,begin+kTopk,int32_t(bound))-begin;
                        }
                    }
                }
                if (session_.validateTopk()) {
                    for (uint32_t q=0;q<kQueries;++q) for (uint32_t k=0;k<kTopk;++k) {
                        const uint32_t i=(b*kQueries+q)*kTopk+k;
                        if (uint32_t(topk[i])>=selectEnd || (k && topk[i-1]>=topk[i]))
                            throw std::invalid_argument("selection TopK must be sorted, unique and within durable bound");
                    }
                }
            }
            r.layer=groups_[cmd.plan.selectionGroup].sourceLayer;
            if (!session_.Start(id,r,decoded,topk,reply,cmd.payloadLayer,bounded ? lengths.data():nullptr)) return false;
            p.active=true; p.frozen=p.committed=p.applied=p.failed=false;
            p.generation=cmd.plan.generation; p.batch=cmd.batch;
            std::fill(p.transfers.begin(),p.transfers.end(),Transfer{});
            for (uint32_t b=0;b<cmd.batch;++b) {
                p.rows[b]=d[b].row;
                rowPlans_[RowIndex(cmd.plan.selectionGroup,d[b].row)]=&p;
            }
        } else {
            if (!p.active || p.generation!=cmd.plan.generation || p.batch!=cmd.batch)
                throw std::invalid_argument("GATHER_ONLY references stale/missing selection plan");
            if (!layer || cmd.transferGeneration<=cmd.plan.generation)
                throw std::invalid_argument("GATHER_ONLY requires a later payload transfer");
            for (uint32_t b=0;b<cmd.batch;++b)
                if (p.rows[b]!=d[b].row) throw std::invalid_argument("GATHER_ONLY request order changed");
            if (!p.frozen || p.failed || !p.transfers[layer-1].consumed) return false;
            if (p.transfers[layer].generation) throw std::invalid_argument("duplicate payload transfer");
            for (const auto& t:p.transfers)
                if (t.generation==cmd.transferGeneration) throw std::invalid_argument("payload generation reused");
            if (!session_.StartFrozen(id,r,p.rows.data(),p.metadata.data(),reply)) return false;
        }
        p.transfers[layer].generation=cmd.transferGeneration;
        contexts_[id]={cmd,&p,layer,reply};
        if (session_.prefetchNext() && layer+1==groups_[cmd.plan.selectionGroup].payloadLayers.size())
            session_.SetNextStatePrefetch(id,groups_[nextGroups_[cmd.plan.selectionGroup]].sourceLayer);
        return true;
    }
    bool PollPrepare(uint32_t id) {
        if (!session_.PollPrepare(id)) return false;
        if (!response(id).missCount) MarkGathered(id);
        return true;
    }
    void StartGather(uint32_t id) {
        const auto& c=contexts_[id];
        const auto& layers=payloadLayers(id);
        // 仅组内自动接续的层共享 Miss 位置。首层混合 Scatter 会重建计划，不能据此预取。
        const bool samePlan=groupGather() && !(config().reserved&kInitFirstSharedScatter);
        const auto next=samePlan && session_.prefetchNext() && c.layer+1<layers.size()
            ? layers[c.layer+1] : UINT32_MAX;
        session_.StartGather(id,next);
    }
    bool PayloadReady(uint32_t id,uint32_t begin,uint32_t count) const {
        return session_.PayloadReady(id,begin,count);
    }
    bool PollGather(uint32_t id) {
        if (!session_.PollGather(id)) return false;
        MarkGathered(id); return true;
    }
    // Pump 只在末条成功 CQE 后进入 POST_REPLY；快照/预取不再占本轮回包前带宽。
    // GATHER_ONLY 不做 CPU commit，但可预取下一组。
    void StartCommit(uint32_t id) {
        auto& c=contexts_[id]; c.plan->transfers[c.layer].dmaDone=true;
        Freeze(id);
        PrefetchNextControl(id);
        session_.StartCommit(id);
    }
    bool PollCommit(uint32_t id) const { return session_.PollCommit(id); }
    void Finish(uint32_t id) {
        auto& c=contexts_[id];
        if (c.command.op==SelectionOp::DU_AND_GATHER) c.plan->committed=true;
        session_.Finish(id);
        if(groupGather() && c.layer+1<c.plan->transfers.size()) {
            c.plan->nextLayer=c.layer+1;
            const uint32_t n=c.command.plan.networkGroup;
            if(pendingTail_[n]-pendingHead_[n]>=pending_[n].size())
                throw std::logic_error("group Gather queue overflow");
            pending_[n][pendingTail_[n]++%pending_[n].size()]=c.command.plan.selectionGroup;
        }
        TryRelease(c.command.plan,*c.plan);
    }
    // 仅旧连接逐层确认；新模式唯一组末APPLIED覆盖全部层。错误不静默重试下一轮。
    // 允许消费确认先于 Host 观察 CQE；它不能单独回收注册源/计划。
    void Consumed(TransferPlanKey key,uint32_t layer,uint64_t generation,uint32_t status) {
        if(groupGather()) throw std::invalid_argument("group Gather has no per-layer consumption ACK");
        auto& p=Lookup(key); auto& t=p.transfers[LayerIndex(key,layer)];
        if (!generation || t.generation!=generation || !t.gathered || t.consumed)
            throw std::invalid_argument("invalid layer consumption acknowledgement");
        if (status) { p.failed=true; return; }
        t.consumed=true;
    }
    void Applied(TransferPlanKey key) {
        auto& p=Lookup(key);
        if (p.failed || p.applied) throw std::invalid_argument("failed/duplicate group APPLIED");
        if(groupGather()) {
            for(const auto& t:p.transfers)
                if(!t.generation || !t.gathered) throw std::invalid_argument("group APPLIED before all payloads gathered");
            // 组末唯一确认覆盖所有层；不再要求或制造逐层ACK。
            for(auto& t:p.transfers) t.consumed=true;
        }
        for (const auto& t:p.transfers)
            if (!t.consumed) throw std::invalid_argument("group APPLIED before every layer consumed");
        p.applied=true; TryRelease(key,p);
    }
    bool PlanActive(TransferPlanKey key) const {
        const auto& p=Slot(key); return p.active && p.generation==key.generation;
    }
private:
    struct Transfer { uint64_t generation=0; bool gathered=false,dmaDone=false,consumed=false; };
    struct Plan {
        bool active=false,frozen=false,committed=false,applied=false,failed=false;
        uint64_t generation=0; uint32_t batch=0;
        size_t nextLayer=0;
        std::array<uint32_t,kMaxGroup> rows{};
        std::vector<uint8_t> metadata;
        std::vector<Transfer> transfers;
    };
    struct Context { SelectionCommand command{}; Plan* plan=nullptr; size_t layer=0; uint8_t* reply=nullptr; };
    void PrefetchNextControl(uint32_t id) const {
        const auto& c=contexts_[id];
        if (!session_.prefetchNext() || c.layer+1!=groups_[c.command.plan.selectionGroup].payloadLayers.size()) return;
        const uint32_t next=nextGroups_[c.command.plan.selectionGroup];
        const auto& p=plans_[next*networkGroups_+c.command.plan.networkGroup];
        const auto* bytes=reinterpret_cast<const uint8_t*>(&p);
        for (size_t offset=0;offset<sizeof(p);offset+=64) __builtin_prefetch(bytes+offset,0,2);
        __builtin_prefetch(bytes+sizeof(p)-1,0,2);
        __builtin_prefetch(p.transfers.data(),0,2);
        for (uint32_t b=0;b<c.command.batch;++b)
            __builtin_prefetch(&rowPlans_[RowIndex(next,c.plan->rows[b])],0,2);
    }
    void ConfirmLast(TransferPlanKey key,Plan& p) {
        if(p.transfers.empty() || !p.transfers.back().gathered)
            throw std::invalid_argument("group APPLIED before last payload");
        if(!groupGather() && !p.transfers.back().consumed)
            Consumed(key,groups_[key.selectionGroup].payloadLayers.back(),p.transfers.back().generation,0);
        Applied(key);
    }
    std::vector<uint64_t> CompactApplied(const std::vector<uint64_t>& applied) const {
        std::vector<uint64_t> compact(groups_.size()*config().requests);
        for(uint32_t g=0;g<groups_.size();++g)
            std::copy_n(applied.begin()+uint64_t(groups_[g].sourceLayer)*config().requests,
                config().requests,compact.begin()+uint64_t(g)*config().requests);
        return compact; // 仅图外REFRESH/DRAIN；热路径没有分配。
    }
    static std::vector<uint32_t> StateMap(const Init& init,const std::vector<SelectionGroup>& groups) {
        if (groups.empty() || groups.front().sourceLayer!=0 || groups.size()>init.layers)
            throw std::invalid_argument("selection topology must start with full layer 0");
        std::vector<uint32_t> map(init.layers);
        for (uint32_t g=0;g<groups.size();++g) {
            const uint32_t begin=groups[g].sourceLayer,end=g+1<groups.size() ? groups[g+1].sourceLayer : init.layers;
            if (begin>=end || end>init.layers || groups[g].payloadLayers.size()!=end-begin-1)
                throw std::invalid_argument("selection topology must cover each full/shared layer exactly once");
            for (uint32_t l=begin;l<end;++l) {
                map[l]=g;
                if (l>begin && groups[g].payloadLayers[l-begin-1]!=l)
                    throw std::invalid_argument("shared layers must follow their full source in order");
            }
        }
        return map;
    }
    uint64_t RowIndex(uint32_t group,uint32_t row) const { return uint64_t(group)*config().requests+row; }
    const Plan& Slot(TransferPlanKey key) const {
        if (key.selectionGroup>=groups_.size() || key.networkGroup>=networkGroups_)
            throw std::invalid_argument("selection/network group out of range");
        return plans_[key.selectionGroup*networkGroups_+key.networkGroup];
    }
    Plan& Slot(TransferPlanKey key) { return const_cast<Plan&>(static_cast<const SelectionSession*>(this)->Slot(key)); }
    Plan& Lookup(TransferPlanKey key) {
        auto& p=Slot(key);
        if (!p.active || p.generation!=key.generation) throw std::invalid_argument("stale selection plan");
        return p;
    }
    size_t LayerIndex(TransferPlanKey key,uint32_t layer) const {
        const auto& group=groups_.at(key.selectionGroup);
        const uint32_t offset=layer-group.sourceLayer-1;
        if (offset>=group.payloadLayers.size() || group.payloadLayers[offset]!=layer)
            throw std::invalid_argument("payload layer does not belong to selection group");
        return offset;
    }
    void MarkGathered(uint32_t id) {
        auto& c=contexts_[id]; c.plan->transfers[c.layer].gathered=true;
    }
    void Freeze(uint32_t id) {
        auto& c=contexts_[id]; auto& p=*c.plan;
        if (c.command.op==SelectionOp::DU_AND_GATHER && !p.frozen) {
            if((config().reserved&kInitFirstSharedScatter) && p.transfers.size()>1)
                session_.FreezeResidentMetadata(id,p.metadata.data());
            else {
                const auto& r=response(id);
                std::memcpy(p.metadata.data(),c.reply,r.metadataBytes);
                std::memcpy(p.metadata.data(),&r,sizeof(r));
            }
            p.frozen=true;
        }
    }
    void TryRelease(TransferPlanKey key,Plan& p) {
        if (!p.applied || !p.committed || p.failed) return;
        for (const auto& t:p.transfers) if (!t.dmaDone || !t.consumed) return;
        for(uint32_t id=0;id<concurrency();++id)
            if(active(id) && contexts_[id].plan==&p) return;
        for (uint32_t b=0;b<p.batch;++b) rowPlans_[RowIndex(key.selectionGroup,p.rows[b])]=nullptr;
        p.active=false;
    }
    std::vector<SelectionGroup> groups_;
    std::vector<uint32_t> nextGroups_;
    uint32_t networkGroups_;
    std::vector<Plan> plans_;
    std::vector<Plan*> rowPlans_;
    std::array<std::vector<uint32_t>,2> pending_;
    std::array<uint64_t,2> pendingHead_{},pendingTail_{};
    uint32_t nextNetwork_=0;
    std::array<Context,2> contexts_{};
    // 最先析构、join worker，再销毁其只读的 frozen metadata。
    // PageSource/fixture 在 session 生命周期内固定；活跃计划不允许 REFRESH。
    Session session_;
};
using SelectionPump=BasicPump<SelectionSession>;
} // namespace remote_du
