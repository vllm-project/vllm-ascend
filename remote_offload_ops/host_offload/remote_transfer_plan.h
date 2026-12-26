// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_du_pages.h"
#include "../aiv_urma/remote_du_protocol.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace remote_du {
// Pool 内部搬运计划，不是 wire ABI。token/slot 由 NPU LIDU 决定；这里无 DU 状态。
struct CopyRecord { int32_t token,slot; };
static_assert(sizeof(CopyRecord)==8);
struct TransferPlanKey {
    uint32_t selectionGroup,networkGroup;
    uint64_t generation;
};

// 一个连接一个 cache，由 poll owner 串行修改控制状态；Gather 可交给 worker，
// 必须在 worker 完成、末条 DMA CQE 和 NPU 消费均完成之后才回收源 backing。
// 所有 vector 只在构造阶段分配；不同层使用相同 ordinal，不排序、不 union、不选择 victim。
class TransferPlanCache {
public:
    TransferPlanCache(uint32_t groups,uint32_t networkGroups,uint32_t maxRows,
        uint32_t recordsPerRow,std::vector<std::vector<uint32_t>> payloadLayers)
        : groups_(groups),networkGroups_(networkGroups),maxRows_(maxRows),
          recordsPerRow_(recordsPerRow),layers_(std::move(payloadLayers)) {
        if (!groups || !networkGroups || !maxRows || maxRows>kMaxGroup || !recordsPerRow ||
            layers_.size()!=groups || uint64_t(maxRows)*recordsPerRow>UINT32_MAX)
            throw std::invalid_argument("invalid transfer plan capacity");
        plans_.resize(uint64_t(groups)*networkGroups);
        for (uint32_t group=0;group<groups;++group) {
            // 没有 shared 后继的 full 不联网，也不为它预留大块 records。
            if (layers_[group].empty()) continue;
            for (size_t i=0;i<layers_[group].size();++i)
                if (std::find(layers_[group].begin(),layers_[group].begin()+i,layers_[group][i])!=layers_[group].begin()+i)
                    throw std::invalid_argument("duplicate plan payload layer");
            for (uint32_t net=0;net<networkGroups;++net) {
                auto& p=plans_[uint64_t(group)*networkGroups+net];
                p.records.resize(uint64_t(maxRows)*recordsPerRow);
                p.transfers.resize(layers_[group].size());
            }
        }
    }

    // counts/rows 是本网络组的紧凑请求顺序；records 按 offsets 顺序紧凑存放。
    // 完成所有校验之后才发布，失败不占用槽，也不改变旧 generation。
    bool Install(TransferPlanKey key,const uint32_t* rows,const uint32_t* counts,
        uint32_t batch,const CopyRecord* records,uint32_t recordCount,
        std::shared_ptr<const PageSource> sourceOwner,uint32_t slotCapacity) {
        auto& p=Slot(key);
        if (p.active) return false;
        if (!key.generation || key.generation<=p.generation || !batch || batch>maxRows_ ||
            !slotCapacity || !rows || !counts || (recordCount && !records))
            throw std::invalid_argument("invalid external copy plan");
        if (!sourceOwner) throw std::invalid_argument("plan requires a pinned page source");
        const auto& source=*sourceOwner;
        if (layers_[key.selectionGroup].empty()) throw std::invalid_argument("plan has no payload consumer");
        ValidateSource(source);
        for (auto layer:layers_[key.selectionGroup])
            if (layer>=source.layers) throw std::invalid_argument("plan payload layer out of range");
        uint64_t total=0;
        for (uint32_t b=0;b<batch;++b) {
            if (rows[b]>=source.rows || counts[b]>recordsPerRow_)
                throw std::invalid_argument("copy plan row/count out of range");
            for (uint32_t previous=0;previous<b;++previous)
                if (rows[b]==rows[previous]) throw std::invalid_argument("duplicate stable request row");
            total+=counts[b];
        }
        if (total!=recordCount) throw std::invalid_argument("copy plan record count mismatch");
        uint32_t offset=0;
        for (uint32_t b=0;b<batch;++b) {
            for (uint32_t m=0;m<counts[b];++m) {
                const auto& record=records[offset+m];
                if (uint32_t(record.token)>=source.boundTokens[rows[b]] || uint32_t(record.slot)>=slotCapacity)
                    throw std::invalid_argument("copy record token/slot out of range");
                for (auto layer:layers_[key.selectionGroup])
                    if (!Page(source,layer,rows[b],uint32_t(record.token)))
                        throw std::invalid_argument("copy plan references an unavailable page");
            }
            offset+=counts[b];
        }
        p.batch=batch; p.count=recordCount; p.offsets[0]=0;
        for (uint32_t b=0;b<batch;++b) {
            p.rows[b]=rows[b]; p.offsets[b+1]=p.offsets[b]+counts[b];
        }
        if (recordCount) std::copy_n(records,recordCount,p.records.begin());
        std::fill(p.transfers.begin(),p.transfers.end(),Transfer{});
        p.source=std::move(sourceOwner);
        p.generation=key.generation; p.active=true;
        return true;
    }

    // worker 使用只读计划；payload 是当前层独占的已注册 reply 区域。
    // 生命周期方法由 poll owner 调用，不能在 Gather 尚未返回时宣告 Gathered。
    void Gather(TransferPlanKey key,uint32_t layer,uint8_t* payload,uint64_t capacityBytes) const {
        const auto& p=Lookup(key);
        const auto& source=*p.source;
        LayerIndex(key,layer);
        if (layer>=source.layers || capacityBytes<uint64_t(p.count)*kTokenBytes || (p.count && !payload))
            throw std::invalid_argument("gather destination capacity mismatch");
        for (uint32_t b=0;b<p.batch;++b) {
            const auto row=p.rows[b];
            for (uint32_t m=p.offsets[b];m<p.offsets[b+1];++m) {
                const uint32_t token=uint32_t(p.records[m].token);
                const auto* page=Page(source,layer,row,token);
                // Install 已校验，PageSource及其页在Release前不可变。
                std::memcpy(payload+uint64_t(m)*kTokenBytes,page+uint64_t(token%kPageTokens)*kTokenBytes,kTokenBytes);
            }
        }
    }

    void BeginTransfer(TransferPlanKey key,uint32_t layer,uint64_t generation) {
        auto& p=Lookup(key);
        auto& t=p.transfers[LayerIndex(key,layer)];
        if (!generation || t.generation) throw std::invalid_argument("duplicate/invalid payload transfer");
        for (const auto& other:p.transfers)
            if (other.generation==generation) throw std::invalid_argument("transfer generation reused across layers");
        t.generation=generation;
    }
    void Gathered(TransferPlanKey key,uint32_t layer,uint64_t generation) {
        auto& t=TransferFor(key,layer,generation);
        if (t.gathered) throw std::invalid_argument("duplicate gather completion");
        t.gathered=true;
    }
    void DmaDone(TransferPlanKey key,uint32_t layer,uint64_t generation) {
        auto& t=TransferFor(key,layer,generation);
        if (!t.gathered || t.dmaDone) throw std::invalid_argument("DMA completion before gather or duplicated");
        t.dmaDone=true;
    }
    // APPLIED 到达和本端 CQE 观察允许乱序；两者均发生才能回收。
    void Applied(TransferPlanKey key,uint32_t layer,uint64_t generation) {
        auto& t=TransferFor(key,layer,generation);
        if (!t.gathered || t.applied) throw std::invalid_argument("invalid payload APPLIED");
        t.applied=true;
    }
    bool Release(TransferPlanKey key) {
        auto& p=Lookup(key);
        for (const auto& t:p.transfers) if (!t.generation || !t.dmaDone || !t.applied) return false;
        p.active=false; p.source.reset(); return true;
    }
    uint32_t Count(TransferPlanKey key) const { return Lookup(key).count; }
    const CopyRecord* Records(TransferPlanKey key) const { return Lookup(key).records.data(); }
    const uint32_t* Offsets(TransferPlanKey key) const { return Lookup(key).offsets.data(); }
private:
    struct Transfer { uint64_t generation=0; bool gathered=false,dmaDone=false,applied=false; };
    struct Plan {
        bool active=false; uint64_t generation=0; uint32_t batch=0,count=0;
        std::array<uint32_t,kMaxGroup> rows{};
        std::array<uint32_t,kMaxGroup+1> offsets{};
        std::vector<CopyRecord> records;
        std::vector<Transfer> transfers;
        std::shared_ptr<const PageSource> source;
    };
    Plan& Slot(TransferPlanKey key) {
        if (key.selectionGroup>=groups_ || key.networkGroup>=networkGroups_)
            throw std::invalid_argument("plan group out of range");
        return plans_[uint64_t(key.selectionGroup)*networkGroups_+key.networkGroup];
    }
    const Plan& Lookup(TransferPlanKey key) const {
        if (key.selectionGroup>=groups_ || key.networkGroup>=networkGroups_)
            throw std::invalid_argument("plan group out of range");
        const auto& p=plans_[uint64_t(key.selectionGroup)*networkGroups_+key.networkGroup];
        if (!p.active || p.generation!=key.generation) throw std::invalid_argument("stale/missing transfer plan");
        return p;
    }
    Plan& Lookup(TransferPlanKey key) { return const_cast<Plan&>(static_cast<const TransferPlanCache*>(this)->Lookup(key)); }
    size_t LayerIndex(TransferPlanKey key,uint32_t layer) const {
        if (key.selectionGroup>=groups_) throw std::invalid_argument("plan group out of range");
        const auto& layers=layers_[key.selectionGroup];
        const auto found=std::find(layers.begin(),layers.end(),layer);
        if (found==layers.end()) throw std::invalid_argument("layer is not a plan consumer");
        return size_t(found-layers.begin());
    }
    Transfer& TransferFor(TransferPlanKey key,uint32_t layer,uint64_t generation) {
        auto& t=Lookup(key).transfers[LayerIndex(key,layer)];
        if (!generation || t.generation!=generation) throw std::invalid_argument("payload generation mismatch");
        return t;
    }
    static void ValidateSource(const PageSource& s) {
        if (!s.capacity || s.capacity%kPageTokens || s.boundTokens.size()!=s.rows ||
            s.bases.size()!=uint64_t(s.layers)*s.rows*(s.capacity/kPageTokens))
            throw std::invalid_argument("invalid page source shape");
        for (auto bound:s.boundTokens) if (bound>s.capacity) throw std::invalid_argument("invalid page source bound");
    }
    static const uint8_t* Page(const PageSource& s,uint32_t layer,uint32_t row,uint32_t token) {
        if (token>=s.capacity) return nullptr;
        return s.bases[(uint64_t(layer)*s.rows+row)*(s.capacity/kPageTokens)+token/kPageTokens];
    }
    uint32_t groups_,networkGroups_,maxRows_,recordsPerRow_;
    std::vector<std::vector<uint32_t>> layers_;
    std::vector<Plan> plans_;
};
} // namespace remote_du
