// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <vector>
#include <array>
#include <memory>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// 四路有序 TopK 的 DU 核心。只有构造/初始化分配内存；PrepareUpdate/CommitIndexUpdate 不分配。
// 不包含 Torch、通信、swapped memory 或线程调度。
namespace sorted_du {
constexpr uint32_t kQueries = 4;
constexpr uint32_t kTopk = 2048;
constexpr uint32_t kCapacity = kQueries * kTopk;
struct Entry { int32_t token; int32_t slot; };
enum class Status : uint32_t { Ok, Pending, BadGeneration, BadInput, NoVictim };
enum class Classifier { Baseline, Unrolled, Pairwise, PairwiseLocal, PairwiseHeads, PairwiseRank, PairwiseSoa,
    PairwiseUnchecked, PairwiseMergeSentinel, PairwiseSentinel };
enum class Prefetch { None, Residency, Marks };
struct ClassifyOptions {
    Classifier algorithm = Classifier::Baseline;
    Prefetch prefetch = Prefetch::None;
    uint32_t distance = 32;
};

// 连续、不重叠的阶段：clear / merge01 / merge23 / match。关闭时不额外读取时钟。
struct ClassifyClock {
    using Clock=std::chrono::steady_clock;
    uint64_t* phases;
    Clock::time_point last;
    void Stamp(uint32_t i,Clock::time_point now) {
        if (phases) { phases[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(now-last).count(); last=now; }
    }
    void Stamp(uint32_t i) { if (phases) Stamp(i,Clock::now()); }
};

class State {
public:
    State(uint32_t sourceCapacity, const std::vector<int32_t>& owners, bool optimized = false,
        ClassifyOptions classify = {})
        : sourceCapacity_(sourceCapacity), owners_(owners), marks_(owners.size()),
          residents_(owners.size() + (classify.algorithm == Classifier::PairwiseSentinel)),
          next_(owners.size() + (classify.algorithm == Classifier::PairwiseSentinel)), misses_(kCapacity),
          free_(owners.size()), optimized_(optimized), classify_(classify)
    {
        if (classify.algorithm == Classifier::Pairwise || classify.algorithm == Classifier::PairwiseLocal ||
            classify.algorithm == Classifier::PairwiseHeads || classify.algorithm == Classifier::PairwiseUnchecked ||
            UsesRank()) merge_.reset(new MergeScratch);
        if (classify.algorithm == Classifier::PairwiseMergeSentinel || UsesResidentSentinel())
            sentinelMerge_.reset(new SentinelMergeScratch);
        for (uint32_t slot = 0; slot < owners.size(); ++slot) {
            if (owners[slot] >= 0) residents_[residentCount_++] = {owners[slot], int32_t(slot)};
            else free_[freeCount_++] = int32_t(slot);
        }
        std::sort(residents_.begin(), residents_.begin() + residentCount_,
            [](Entry a, Entry b) { return a.token < b.token; });
        if (UsesResidentSentinel()) residents_[residentCount_] = {INT32_MAX,-1};
        if (UsesRank()) {
            rank_.reset(new RankStorage);
            rank_->bySlot.resize(owners.size());
            if (classify.algorithm == Classifier::PairwiseSoa) {
                rank_->tokens.resize(owners.size()); rank_->slots.resize(owners.size());
                rank_->nextTokens.resize(owners.size()); rank_->nextSlots.resize(owners.size());
                for (uint32_t r=0;r<residentCount_;++r) {
                    rank_->tokens[r]=residents_[r].token; rank_->slots[r]=residents_[r].slot;
                }
                // 真正使用 SoA，不在热路径维护重复的 AoS 副本。
                std::vector<Entry>().swap(residents_); std::vector<Entry>().swap(next_);
                RebuildRanks<true>();
            } else RebuildRanks<false>();
        }
    }

    // 与生产 ClassifySortedTopk 一样：四路最小值/路由掩码 + resident 顺序扫描。
    // 当前索引不在 PrepareUpdate 中修改；同一 request/layer 只保留一个 pending。
    Status PrepareUpdate(const int32_t* topk, uint64_t generation,
        uint64_t* classifyNs = nullptr, uint64_t* allocateNs = nullptr, uint64_t* classifyPhases = nullptr)
    {
        switch (classify_.algorithm) {
        case Classifier::Unrolled:
            return DispatchPrefetch<Classifier::Unrolled>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::Pairwise:
            return DispatchPrefetch<Classifier::Pairwise>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseUnchecked:
            return DispatchPrefetch<Classifier::PairwiseUnchecked>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseMergeSentinel:
            return DispatchPrefetch<Classifier::PairwiseMergeSentinel>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseSentinel:
            return DispatchPrefetch<Classifier::PairwiseSentinel>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseLocal:
            return DispatchPrefetch<Classifier::PairwiseLocal>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseHeads:
            return DispatchPrefetch<Classifier::PairwiseHeads>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseRank:
            return DispatchPrefetch<Classifier::PairwiseRank>(topk,generation,classifyNs,allocateNs,classifyPhases);
        case Classifier::PairwiseSoa:
            return DispatchPrefetch<Classifier::PairwiseSoa>(topk,generation,classifyNs,allocateNs,classifyPhases);
        default:
            return DispatchPrefetch<Classifier::Baseline>(topk,generation,classifyNs,allocateNs,classifyPhases);
        }
    }
    template<Classifier A>
    Status DispatchPrefetch(const int32_t* topk,uint64_t generation,uint64_t* classifyNs,uint64_t* allocateNs,uint64_t* phases) {
        switch (classify_.prefetch) {
        case Prefetch::Residency: return DispatchOptimized<A,Prefetch::Residency>(topk,generation,classifyNs,allocateNs,phases);
        case Prefetch::Marks: return DispatchOptimized<A,Prefetch::Marks>(topk,generation,classifyNs,allocateNs,phases);
        default: return DispatchOptimized<A,Prefetch::None>(topk,generation,classifyNs,allocateNs,phases);
        }
    }
    template<Classifier A, Prefetch P>
    Status DispatchOptimized(const int32_t* topk,uint64_t generation,uint64_t* classifyNs,uint64_t* allocateNs,uint64_t* phases) {
        return optimized_ ? Prepare<true,A,P>(topk,generation,classifyNs,allocateNs,phases) :
            Prepare<false,A,P>(topk,generation,classifyNs,allocateNs,phases);
    }
    template<bool Optimized, Classifier A = Classifier::Baseline, Prefetch P = Prefetch::None>
    Status Prepare(const int32_t* topk, uint64_t generation,
        uint64_t* classifyNs, uint64_t* allocateNs, uint64_t* phases = nullptr)
    {
        if (pending_) return Status::Pending;
        if (!generation || generation <= committed_) return Status::BadGeneration;
        if (phases) std::fill_n(phases,4,uint64_t{0});
        const auto start = (classifyNs || phases) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ClassifyClock clock{phases,start};
        std::fill(marks_.begin(), marks_.end(), uint8_t{0});
        missCount_ = hitCount_ = 0;
        clock.Stamp(0);
        if constexpr (A != Classifier::Baseline) {
            Status status;
            if constexpr (A == Classifier::Unrolled) status = ClassifyUnrolled<P>(topk);
            else if constexpr (A == Classifier::PairwiseLocal) status = ClassifyPairwiseLocal<P,false>(topk,clock);
            else if constexpr (A == Classifier::PairwiseHeads) status = ClassifyPairwiseLocal<P,true>(topk,clock);
            else if constexpr (A == Classifier::PairwiseRank) status = ClassifyPairwise<P,true,false>(topk,clock);
            else if constexpr (A == Classifier::PairwiseSoa) status = ClassifyPairwise<P,true,true>(topk,clock);
            else if constexpr (A == Classifier::PairwiseUnchecked) status = ClassifyPairwise<P,false,false,false>(topk,clock);
            else if constexpr (A == Classifier::PairwiseMergeSentinel) status = ClassifyPairwise<P,false,false,false,true>(topk,clock);
            else if constexpr (A == Classifier::PairwiseSentinel) status = ClassifyPairwise<P,false,false,false,true,true>(topk,clock);
            else status = ClassifyPairwise<P>(topk,clock);
            if (status != Status::Ok) return status;
        } else {
            uint32_t position[4]{};
            int32_t heads[4] = {topk[0], topk[kTopk], topk[2*kTopk], topk[3*kTopk]};
#if defined(__aarch64__)
            int32x4_t vectorHeads = vld1q_s32(heads);
#endif
            uint32_t resident = 0;
            for (;;) {
#if defined(__aarch64__)
                const int32x4_t values = Optimized ? vectorHeads : vld1q_s32(heads);
                const int32_t token = vminvq_s32(values);
                const uint32_t bits[4] = {1, 2, 4, 8};
                const uint32_t advanceMask = vaddvq_u32(vandq_u32(
                    vceqq_s32(values, vdupq_n_s32(token)), vld1q_u32(bits)));
#else
                const int32_t token = std::min(std::min(heads[0], heads[1]), std::min(heads[2], heads[3]));
                uint32_t advanceMask = 0;
                for (uint32_t q = 0; q < 4; ++q) advanceMask |= uint32_t(heads[q] == token) << q;
#endif
                if (token == INT32_MAX) {
                    for (uint32_t q = 0; q < 4; ++q)
                        if (position[q] != kTopk) return Status::BadInput;
                    break;
                }
                if (token < 0 || uint32_t(token) >= sourceCapacity_) return Status::BadInput;
                ScanResident<P>(resident,token);
                if (resident < residentCount_ && residents_[resident].token == token) {
                    marks_[residents_[resident++].slot] = 1;
                    ++hitCount_;
                } else {
                    misses_[missCount_++] = {token, -1};
                }
                // 仅用于推进当前四路 head，不存储/输出 query 归属。
                for (uint32_t q = 0; q < 4; ++q) if (advanceMask & (1U << q)) {
                    const uint32_t p = ++position[q];
                    const int32_t next = p < kTopk ? topk[q * kTopk + p] : INT32_MAX;
                    if (p < kTopk && next <= token) return Status::BadInput;
#if defined(__aarch64__)
                    if (Optimized) {
                        switch (q) {
                        case 0: vectorHeads=vsetq_lane_s32(next,vectorHeads,0); break;
                        case 1: vectorHeads=vsetq_lane_s32(next,vectorHeads,1); break;
                        case 2: vectorHeads=vsetq_lane_s32(next,vectorHeads,2); break;
                        case 3: vectorHeads=vsetq_lane_s32(next,vectorHeads,3); break;
                        }
                    } else
#endif
                    heads[q] = next;
                }
            }
        }
        if (classifyNs || phases) {
            const auto end=std::chrono::steady_clock::now();
            clock.Stamp(3,end);
            if (classifyNs) *classifyNs=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        }
        const auto allocateStart = allocateNs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t freeCount = freeCount_, hand = victimHand_;
        for (uint32_t i = 0; i < missCount_; ++i) {
            int32_t slot;
            if (freeCount) slot = free_[--freeCount];
            else {
                uint32_t scanned = 0;
                while (scanned < owners_.size() && SlotMark<A>(hand)) {
                    hand = (hand + 1) % owners_.size();
                    ++scanned;
                }
                if (scanned == owners_.size()) return Status::NoVictim;
                slot = int32_t(hand);
                hand = (hand + 1) % owners_.size();
            }
            SlotMark<A>(slot) = 2;
            misses_[i].slot = slot;
        }
        pendingFreeCount_ = freeCount;
        pendingHand_ = hand;
        pending_ = generation;
        if (allocateNs) *allocateNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-allocateStart).count();
        return Status::Ok;
    }

    // 仅 CPU 索引提交，不代表 NPU 已安装/消费完成；这两者由 Session 的串行契约区分。
    Status CommitIndexUpdate(uint64_t generation, uint64_t* phases = nullptr)
    {
        if (classify_.algorithm==Classifier::PairwiseRank) return CommitRank<false>(generation,phases);
        if (classify_.algorithm==Classifier::PairwiseSoa) return CommitRank<true>(generation,phases);
        if (generation == committed_) return Status::Ok;
        if (!pending_ || generation != pending_) return Status::BadGeneration;
        using Clock = std::chrono::steady_clock;
        auto start = phases ? Clock::now() : Clock::time_point{};
        const auto stamp = [&](uint32_t i) {
            if (phases) { const auto now=Clock::now(); phases[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(now-start).count(); start=now; }
        };
        uint32_t old = 0, miss = 0, count = 0;
        while (old < residentCount_ || miss < missCount_) {
            while (old < residentCount_ && marks_[residents_[old].slot] == 2) ++old;
            if (miss < missCount_ && (old == residentCount_ ||
                    misses_[miss].token < residents_[old].token)) next_[count++] = misses_[miss++];
            else if (old < residentCount_) {
                if (!optimized_) next_[count++] = residents_[old++];
                else {
                    const uint32_t begin=old++;
                    while (old<residentCount_ && marks_[residents_[old].slot]!=2 &&
                        (miss==missCount_ || residents_[old].token<misses_[miss].token)) ++old;
                    std::memcpy(next_.data()+count,residents_.data()+begin,(old-begin)*sizeof(Entry));
                    count+=old-begin;
                }
            }
        }
        stamp(0);
        for (uint32_t i = 0; i < missCount_; ++i) owners_[misses_[i].slot] = misses_[i].token;
        stamp(1);
        residents_.swap(next_);
        residentCount_ = count;
        if (UsesResidentSentinel()) residents_[residentCount_] = {INT32_MAX,-1};
        freeCount_ = pendingFreeCount_;
        victimHand_ = pendingHand_;
        committed_ = pending_;
        pending_ = 0;
        stamp(2);
        return Status::Ok;
    }
    const Entry* misses() const { return misses_.data(); }
    uint32_t missCount() const { return missCount_; }
    uint32_t hitCount() const { return hitCount_; }
    uint64_t pending() const { return pending_; }
    uint64_t committed() const { return committed_; }
    const std::vector<int32_t>& owners() const { return owners_; }
private:
    // rank 标记仅 CPU worker 访问；Prepare/Commit 都不分配内存。
    struct RankStorage {
        std::vector<uint32_t> bySlot;
        std::vector<int32_t> tokens,slots,nextTokens,nextSlots;
    };
    bool UsesRank() const {
        return classify_.algorithm==Classifier::PairwiseRank || classify_.algorithm==Classifier::PairwiseSoa;
    }
    bool UsesResidentSentinel() const { return classify_.algorithm==Classifier::PairwiseSentinel; }
    template<bool Soa> int32_t ResidentToken(uint32_t r) const {
        if constexpr (Soa) return rank_->tokens[r];
        else return residents_[r].token;
    }
    template<bool Soa> int32_t ResidentSlot(uint32_t r) const {
        if constexpr (Soa) return rank_->slots[r];
        else return residents_[r].slot;
    }
    template<Classifier A> uint8_t& SlotMark(uint32_t slot) {
        if constexpr (A==Classifier::PairwiseRank || A==Classifier::PairwiseSoa)
            return marks_[rank_->bySlot[slot]];
        else return marks_[slot];
    }
    template<bool Soa> void RebuildRanks() {
        for (uint32_t r=0;r<residentCount_;++r) rank_->bySlot[ResidentSlot<Soa>(r)]=r;
        // 空闲 slot 使用 marks 尾部的独立位置；同轮耗尽 free list 后，hand 不能再次选中它们。
        for (uint32_t i=0;i<freeCount_;++i) rank_->bySlot[free_[i]]=residentCount_+i;
    }
    template<bool Soa> Status CommitRank(uint64_t generation,uint64_t* phases) {
        if (generation==committed_) return Status::Ok;
        if (!pending_ || generation!=pending_) return Status::BadGeneration;
        using Clock=std::chrono::steady_clock;
        auto start=phases ? Clock::now() : Clock::time_point{};
        const auto stamp=[&](uint32_t i) {
            if (phases) { const auto now=Clock::now(); phases[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(now-start).count(); start=now; }
        };
        uint32_t old=0,miss=0,count=0;
        while (old<residentCount_ || miss<missCount_) {
            while (old<residentCount_ && marks_[old]==2) ++old;
            Entry entry;
            if (miss<missCount_ && (old==residentCount_ || misses_[miss].token<ResidentToken<Soa>(old)))
                entry=misses_[miss++];
            else if (old<residentCount_) {
                entry={ResidentToken<Soa>(old),ResidentSlot<Soa>(old)}; ++old;
            } else break;
            if constexpr (Soa) { rank_->nextTokens[count]=entry.token; rank_->nextSlots[count]=entry.slot; }
            else next_[count]=entry;
            ++count;
        }
        stamp(0);
        for (uint32_t i=0;i<missCount_;++i) owners_[misses_[i].slot]=misses_[i].token;
        stamp(1);
        if constexpr (Soa) { rank_->tokens.swap(rank_->nextTokens); rank_->slots.swap(rank_->nextSlots); }
        else residents_.swap(next_);
        residentCount_=count; freeCount_=pendingFreeCount_; victimHand_=pendingHand_;
        RebuildRanks<Soa>(); // 新增的 slot -> 排名间接写只在 Commit 执行。
        committed_=pending_; pending_=0;
        stamp(2); // finalize 包含重建逆向表，仍计入总 commit_us。
        return Status::Ok;
    }
    // 只有 pairwise 在初始化分配：32KiB token，不存储 query 归属。
    struct MergeScratch {
        std::array<int32_t,kCapacity> tokens;
    };
    // 两条最长 4096 的归并结果各留一个结束哨兵；不改变原候选的 scratch 容量/布局。
    struct SentinelMergeScratch {
        std::array<int32_t,kCapacity+2> tokens;
    };
    template<Prefetch P, bool Rank=false, bool Soa=false, bool Sentinel=false>
    inline void ScanResident(uint32_t& i,int32_t token) {
        while (Sentinel || i < residentCount_) {
            if constexpr (P != Prefetch::None) {
                // residency 每 8 条采样一次；marks 每条预取，rank 模式直接按排名寻址。
                if ((P == Prefetch::Marks || (i & 7) == 0) &&
                    classify_.distance < residentCount_ - i) {
                    const uint32_t future = i + classify_.distance;
                    if constexpr (P == Prefetch::Residency) {
                        if constexpr (Soa) __builtin_prefetch(rank_->tokens.data()+future,0,1);
                        else __builtin_prefetch(residents_.data()+future,0,1);
                    } else if constexpr (Rank) __builtin_prefetch(marks_.data()+future,1,1);
                    else
                        __builtin_prefetch(marks_.data()+residents_[future].slot,1,1);
                }
            }
            if (ResidentToken<Soa>(i) >= token) break;
            ++i;
        }
    }
    template<Prefetch P, bool Rank=false, bool Soa=false, bool Sentinel=false>
    inline void ClassifyToken(uint32_t& resident,int32_t token) {
        ScanResident<P,Rank,Soa,Sentinel>(resident,token);
        if ((Sentinel || resident < residentCount_) && ResidentToken<Soa>(resident) == token) {
            if constexpr (Rank) marks_[resident++] = 1;
            else marks_[residents_[resident++].slot] = 1;
            ++hitCount_;
            return;
        }
        misses_[missCount_++] = {token,-1};
    }
    template<bool Checked=true>
    inline bool Advance(const int32_t* row,uint32_t& position,int32_t& head) const {
        const int32_t old = head;
        head = ++position < kTopk ? row[position] : INT32_MAX;
        if constexpr (Checked) return position == kTopk || (head > old && uint32_t(head) < sourceCapacity_);
        return true;
    }
    template<Prefetch P>
    Status ClassifyUnrolled(const int32_t* topk) {
        const int32_t *q0=topk,*q1=topk+kTopk,*q2=topk+2*kTopk,*q3=topk+3*kTopk;
        uint32_t p0=0,p1=0,p2=0,p3=0,resident=0;
        int32_t h0=q0[0],h1=q1[0],h2=q2[0],h3=q3[0];
        if (uint32_t(h0)>=sourceCapacity_ || uint32_t(h1)>=sourceCapacity_ ||
            uint32_t(h2)>=sourceCapacity_ || uint32_t(h3)>=sourceCapacity_) return Status::BadInput;
        for (;;) {
            const int32_t token=std::min(std::min(h0,h1),std::min(h2,h3));
            if (token==INT32_MAX) return Status::Ok;
            ClassifyToken<P>(resident,token);
            if (h0==token && !Advance(q0,p0,h0)) return Status::BadInput;
            if (h1==token && !Advance(q1,p1,h1)) return Status::BadInput;
            if (h2==token && !Advance(q2,p2,h2)) return Status::BadInput;
            if (h3==token && !Advance(q3,p3,h3)) return Status::BadInput;
        }
    }
    // Unchecked 用于已校验的 capture 或遵守协议的可信 LIS；保留结束边界，不接受 padding/重复 token。
    template<bool Checked=true>
    uint32_t MergePair(const int32_t* a,const int32_t* b,int32_t* out) {
        uint32_t i=0,j=0,n=0;
        int32_t x=a[0],y=b[0];
        if constexpr (Checked) {
            if (uint32_t(x)>=sourceCapacity_ || uint32_t(y)>=sourceCapacity_) return 0;
        }
        while (i<kTopk || j<kTopk) {
            const int32_t token=std::min(x,y);
            out[n++]=token;
            if (x==token && !Advance<Checked>(a,i,x)) return 0;
            if (y==token && !Advance<Checked>(b,j,y)) return 0;
        }
        return n;
    }
    template<Prefetch P, bool Rank=false, bool Soa=false, bool Checked=true,
        bool MergeSentinel=false, bool ResidentSentinel=false>
    Status ClassifyPairwise(const int32_t* topk,ClassifyClock& clock) {
        int32_t* a;
        if constexpr (MergeSentinel) a=sentinelMerge_->tokens.data();
        else a=merge_->tokens.data();
        auto* b=a+2*kTopk+MergeSentinel;
        const uint32_t na=MergePair<Checked>(topk,topk+kTopk,a);
        clock.Stamp(1);
        const uint32_t nb=MergePair<Checked>(topk+2*kTopk,topk+3*kTopk,b);
        clock.Stamp(2);
        if (!na || !nb) return Status::BadInput;
        uint32_t i=0,j=0,resident=0;
        if constexpr (MergeSentinel) {
            // 有效 token 严格小于 INT32_MAX，必须在 ClassifyToken 前识别结束哨兵。
            // 两次写入也计入 match 阶段；不覆盖 TopK 或原始 owners。
            a[na]=INT32_MAX; b[nb]=INT32_MAX;
            for (;;) {
                const int32_t x=a[i],y=b[j],token=std::min(x,y);
                if (token==INT32_MAX) break;
                ClassifyToken<P,Rank,Soa,ResidentSentinel>(resident,token);
                i+=x==token; j+=y==token;
            }
        } else {
            while (i<na || j<nb) {
                const int32_t x=i<na ? a[i] : INT32_MAX, y=j<nb ? b[j] : INT32_MAX;
                const int32_t token=std::min(x,y);
                ClassifyToken<P,Rank,Soa>(resident,token);
                i+=x==token; j+=y==token;
            }
        }
        return Status::Ok;
    }
    // 两个独立 A/B：局部化循环状态；进一步仅加载被消费的 head。
    // MergePair、预取频率/位置、输入校验和所有输出保持原语义。
    template<Prefetch P, bool KeepHeads>
    Status ClassifyPairwiseLocal(const int32_t* topk,ClassifyClock& clock) {
        auto* a=merge_->tokens.data(); auto* b=a+2*kTopk;
        const uint32_t na=MergePair(topk,topk+kTopk,a);
        clock.Stamp(1);
        const uint32_t nb=MergePair(topk+2*kTopk,topk+3*kTopk,b);
        clock.Stamp(2);
        if (!na || !nb) return Status::BadInput;
        const Entry* residents=residents_.data();
        uint8_t* marks=marks_.data();
        Entry* misses=misses_.data();
        const uint32_t residentCount=residentCount_,distance=classify_.distance;
        uint32_t i=0,j=0,r=0,hits=0,missCount=0;
        int32_t x=0,y=0;
        if constexpr (KeepHeads) { x=a[0]; y=b[0]; }
        while (i<na || j<nb) {
            if constexpr (!KeepHeads) { x=i<na ? a[i] : INT32_MAX; y=j<nb ? b[j] : INT32_MAX; }
            const int32_t token=std::min(x,y);
            while (r<residentCount) {
                if constexpr (P!=Prefetch::None) {
                    if ((P==Prefetch::Marks || (r&7)==0) && distance<residentCount-r) {
                        if constexpr (P==Prefetch::Residency)
                            __builtin_prefetch(residents+r+distance,0,1);
                        else
                            __builtin_prefetch(marks+residents[r+distance].slot,1,1);
                    }
                }
                if (residents[r].token>=token) break;
                ++r;
            }
            if (r<residentCount && residents[r].token==token) {
                marks[residents[r++].slot]=1;
                ++hits;
            } else {
                misses[missCount++]={token,-1};
            }
            if constexpr (KeepHeads) {
                if (x==token) x=++i<na ? a[i] : INT32_MAX;
                if (y==token) y=++j<nb ? b[j] : INT32_MAX;
            } else {
                i+=x==token; j+=y==token;
            }
        }
        hitCount_=hits;
        missCount_=missCount;
        return Status::Ok;
    }
    uint32_t sourceCapacity_;
    std::vector<int32_t> owners_;
    std::vector<uint8_t> marks_;
    std::vector<Entry> residents_, next_, misses_;
    std::vector<int32_t> free_;
    uint32_t residentCount_ = 0, freeCount_ = 0, victimHand_ = 0;
    uint32_t pendingFreeCount_ = 0, pendingHand_ = 0, missCount_ = 0, hitCount_ = 0;
    uint64_t pending_ = 0, committed_ = 0;
    bool optimized_;
    ClassifyOptions classify_;
    std::unique_ptr<MergeScratch> merge_;
    std::unique_ptr<RankStorage> rank_;
    std::unique_ptr<SentinelMergeScratch> sentinelMerge_;
};
} // namespace sorted_du
