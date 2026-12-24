// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// 可信 LIS：四路各 2048 个严格递增 token，位于 [0, sourceCapacity)，slot 足够容纳 union。
// 生产固定 flat 查表＋MergePair locality=2 预取；只在构造时分配，无内部计时。
// 仅 CPU bench 在编译时覆盖；生产构建默认保持开启，不增加逐 token 运行时分支。
#ifndef REMOTE_DU_BENCH_INDEX_PREFETCH
#define REMOTE_DU_BENCH_INDEX_PREFETCH 1
#endif
static_assert(REMOTE_DU_BENCH_INDEX_PREFETCH == 0 || REMOTE_DU_BENCH_INDEX_PREFETCH == 1,
    "REMOTE_DU_BENCH_INDEX_PREFETCH must be 0 or 1");
namespace sorted_du {
constexpr uint32_t kTopk=2048, kCapacity=4*kTopk;
struct Entry { int32_t token,slot; };
// 每个在途请求复用一份，不随 layer 扩张；只有 count 需要逐轮清零。
struct alignas(128) MissPlan {
    std::array<uint8_t,kCapacity> origins;
    std::array<std::array<uint32_t,kTopk>,4> routes;
    std::array<uint32_t,4> counts{};
    // 混合模式在Session初始化时预分配；S1保留真实miss/ordinal，后续层沿用块视图。
    std::vector<Entry> scatterEntries;
};
class State {
public:
    State(const State&)=delete;
    State& operator=(const State&)=delete;
    // externalIndex 仅供内存穿刺；调用者保证容量及生命周期，算法和热路径不分支。
    explicit State(const std::vector<int32_t>& owners,uint32_t sourceCapacity,int32_t* externalIndex=nullptr)
        : owners_(owners),marks_(owners.size()),misses_(kCapacity),
          free_(owners.size()),indexStorage_(externalIndex ? 0 : sourceCapacity),
          tokenSlots_(externalIndex ? externalIndex : indexStorage_.data()),lookupSlots_(tokenSlots_) {
        std::fill_n(tokenSlots_,sourceCapacity,-1);
        for (uint32_t s=0;s<owners.size();++s) {
            if (owners[s]>=0) {
                tokenSlots_[owners[s]]=int32_t(s);
            } else free_[freeCount_++]=int32_t(s);
        }
    }
    // 主/辅各写 merge_ 的独立半区，其它状态只读；主线程必须等 helper 完成后才能分类。
    uint32_t MergeQueries(const int32_t* topk,uint32_t pair,MissPlan& plan) {
        const uint32_t offset=pair*2*kTopk;
        return MergePair(topk+offset,topk+offset+kTopk,merge_.data()+offset,lookupSlots_,
            plan.origins.data()+offset,uint8_t(1U<<(pair*2)));
    }
    // v6新满页在HBM：仅归并四路有序TopK的远端前缀；零长度不能读取a[0]。
    uint32_t MergeQueries(const int32_t* topk,uint32_t pair,MissPlan& plan,const uint32_t* lengths) {
        if(!lengths) return MergeQueries(topk,pair,plan);
        const uint32_t offset=pair*2*kTopk;
        const auto* a=topk+offset; const auto* b=a+kTopk;
        auto* out=merge_.data()+offset; auto* origins=plan.origins.data()+offset;
        const uint32_t na=lengths[pair*2],nb=lengths[pair*2+1];
        const uint8_t bit=uint8_t(1U<<(pair*2));
        uint32_t i=0,j=0,n=0;
        int32_t x=na ? a[0]:INT32_MAX,y=nb ? b[0]:INT32_MAX;
        while(i<na || j<nb) {
            const auto token=std::min(x,y); out[n]=token;
            origins[n++]=uint8_t((x==token ? bit:0)|(y==token ? bit<<1:0));
            if constexpr(REMOTE_DU_BENCH_INDEX_PREFETCH) __builtin_prefetch(lookupSlots_+token,0,2);
            if(x==token) x=++i<na ? a[i]:INT32_MAX;
            if(y==token) y=++j<nb ? b[j]:INT32_MAX;
        }
        return n;
    }
    __attribute__((always_inline)) inline void ClassifyMerged(uint32_t na,uint32_t nb,MissPlan& plan) {
        const auto* a=merge_.data(); const auto* b=a+2*kTopk;
        auto* marks=marks_.data(); auto* misses=misses_.data();
        const auto* tokenSlots=lookupSlots_;
        uint32_t hitCount=0,missCount=0,i=0,j=0;
        plan.counts.fill(0);
        while (i<na || j<nb) {
            const int32_t x=i<na ? a[i] : INT32_MAX,y=j<nb ? b[j] : INT32_MAX;
            const int32_t token=std::min(x,y),slot=tokenSlots[token];
            if (slot>=0) { marks[slot]=1; ++hitCount; }
            else {
                uint32_t queries=(x==token ? plan.origins[i] : 0) |
                    (y==token ? plan.origins[2*kTopk+j] : 0);
                uint32_t install=0x80000000U;
                while (queries) {
                    const uint32_t q=__builtin_ctz(queries);
                    plan.routes[q][plan.counts[q]++]=missCount|install;
                    install=0; queries&=queries-1;
                }
                misses[missCount++]={token,-1};
            }
            i+=x==token; j+=y==token;
        }
        hitCount_=hitCount; missCount_=logicalMissCount_=missCount;
    }
    void AllocateMissSlots() {
        uint32_t count=freeCount_,hand=victimHand_;
        for (uint32_t m=0;m<missCount_;++m) {
            int32_t slot;
            if (count) slot=free_[--count];
            else {
                while (marks_[hand]) hand=(hand+1)%owners_.size();
                slot=int32_t(hand); hand=(hand+1)%owners_.size();
            }
            marks_[slot]=2; misses_[m].slot=slot;
        }
        pendingFreeCount_=count; pendingHand_=hand;
    }
    // 单起点连续回填，不更改resident分配器。merge_在helper完成后已无读者，
    // 先存真实miss token，再原位转为ordinal->slot，避免新增逐层工作区。
    void AllocateMissBlocks(MissPlan& plan,bool firstScatter=false) {
        const uint32_t misses=missCount_;
        for(uint32_t i=0;i<misses;++i) merge_[i]=misses_[i].token;
        uint32_t hand=((victimHand_+127)/128*128)%owners_.size(),m=0,n=0;
        while(m<misses) {
            const uint32_t slot=hand;
            if(marks_[slot]==1) misses_[n]={owners_[slot],int32_t(slot)};
            else {
                const auto token=merge_[m]; merge_[m++]=int32_t(slot);
                misses_[n]={token,int32_t(slot)};
                if(firstScatter) plan.scatterEntries[m-1]=misses_[n];
            }
            ++n; hand=(hand+1)%owners_.size();
        }
        if(!firstScatter) for(uint32_t q=0;q<4;++q) for(uint32_t i=0;i<plan.counts[q];++i)
            plan.routes[q][i]=uint32_t(merge_[plan.routes[q][i]&0x7fffffffU]);
        missCount_=n; pendingFreeCount_=0;
        pendingHand_=misses ? ((hand+127)/128*128)%owners_.size():victimHand_;
    }
    void CommitIndexUpdate(uint64_t generation) {
        // 分类只读 flat 索引；按 miss 更新双向映射，不再重建无人读取的有序 residency。
        for (uint32_t m=0;m<missCount_;++m) {
            const auto entry=misses_[m];
            const int32_t victim=owners_[entry.slot];
            if(victim==entry.token) continue; // 原位重传hit，不修改权威映射。
            if (victim>=0) tokenSlots_[victim]=-1;
            tokenSlots_[entry.token]=entry.slot;
            owners_[entry.slot]=entry.token;
        }
        freeCount_=pendingFreeCount_; victimHand_=pendingHand_;
        std::fill(marks_.begin(),marks_.end(),uint8_t{0});
        committed_=generation;
    }
    const Entry* misses() const { return misses_.data(); }
    uint32_t missCount() const { return missCount_; }
    uint32_t logicalMissCount() const { return logicalMissCount_; }
    uint32_t hitCount() const { return hitCount_; }
    uint64_t committed() const { return committed_; }
    const int32_t* index() const { return tokenSlots_; }
    // 仅本state的主worker设置，helper提交之前绑定、Wait之后解除。
    // 权威索引仍是tokenSlots_，Commit只更新权威副本；工作区journal由Session负责。
    void SetLookupIndex(const int32_t* index) { lookupSlots_=index ? index : tokenSlots_; }
    const std::vector<int32_t>& owners() const { return owners_; }
    // 只预取对象描述字段，不读取可变计数、不扫描索引/merge工作区。
    // tokenSlots_及计数器位于内嵌32KiB merge_之后，不能只预取this。
    void PrefetchMetadata() const {
        __builtin_prefetch(&owners_,0,2);
        __builtin_prefetch(&marks_,0,2);
        __builtin_prefetch(&misses_,0,2);
        __builtin_prefetch(&free_,0,2);
        __builtin_prefetch(&tokenSlots_,0,2);
        __builtin_prefetch(&freeCount_,0,2);
        __builtin_prefetch(&committed_,0,2);
    }
private:
    static uint32_t MergePair(const int32_t* a,const int32_t* b,int32_t* out,const int32_t* index,
        uint8_t* origins,uint8_t bit) {
        uint32_t i=0,j=0,n=0; int32_t x=a[0],y=b[0];
        while (i<kTopk || j<kTopk) {
            const int32_t token=std::min(x,y); out[n]=token;
            origins[n++]=uint8_t((x==token ? bit : 0)|(y==token ? bit<<1 : 0));
            if constexpr (REMOTE_DU_BENCH_INDEX_PREFETCH) __builtin_prefetch(index+token,0,2);
            if (x==token) x=++i<kTopk ? a[i] : INT32_MAX;
            if (y==token) y=++j<kTopk ? b[j] : INT32_MAX;
        }
        return n;
    }
    std::vector<int32_t> owners_;
    std::vector<uint8_t> marks_;
    std::vector<Entry> misses_;
    std::vector<int32_t> free_;
    std::array<int32_t,kCapacity> merge_;
    std::vector<int32_t> indexStorage_;
    int32_t* tokenSlots_;
    const int32_t* lookupSlots_;
    uint32_t freeCount_=0,victimHand_=0;
    uint32_t pendingFreeCount_=0,pendingHand_=0,missCount_=0,logicalMissCount_=0,hitCount_=0;
    uint64_t committed_=0;
};
} // namespace sorted_du
