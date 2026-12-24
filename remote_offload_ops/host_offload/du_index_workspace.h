// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "probe_memory.h"
#include "sorted_du.h"
#include <mutex>
#include <chrono>

namespace remote_du {
// 每个在途请求固定两个快照，不随模型层数增长。普通DRAM仍保存全部权威索引。
// mutex只保护可选快照复制与稀疏提交，不把DU分类或gather串行化。
class IndexWorkspace {
public:
    IndexWorkspace(uint32_t capacity,int32_t* data)
        : capacity_(capacity) {
        for(unsigned i=0;i<2;++i) entries_[i].data=data+i*capacity;
    }
    // 返回是否已预加载；版本变化或row重排时重新复制，绝不沿用旧快照。
    bool Activate(sorted_du::State& state,std::mutex& gate) {
        std::lock_guard<std::mutex> lock(gate);
        for(unsigned i=0;i<2;++i) if(Matches(entries_[i],state)) {
            current_=i; state.SetLookupIndex(entries_[i].data); return true;
        }
        current_^=1;
        Load(entries_[current_],state);
        state.SetLookupIndex(entries_[current_].data);
        return false;
    }
    void Prefetch(sorted_du::State& state,std::mutex& gate,bool timing) {
        const auto start=timing ? Now() : 0;
        PrefetchImpl(state,gate);
        if(timing) prefetchNs_+=Now()-start;
    }
    uint64_t TakePrefetchNs() { const auto ns=prefetchNs_; prefetchNs_=0; return ns; }
private:
    static uint64_t Now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void PrefetchImpl(sorted_du::State& state,std::mutex& gate) {
        std::unique_lock<std::mutex> lock(gate,std::try_to_lock);
        if(!lock.owns_lock()) return; // 预加载不能等待另一个在途group提交。
        for(const auto& e:entries_) if(Matches(e,state)) return;
        Load(entries_[current_^1],state);
    }
public:
    void Commit(sorted_du::State& state,std::mutex& gate,uint64_t generation) {
        std::lock_guard<std::mutex> lock(gate);
        // 当前快照也应用同一稀疏journal；无需整表回写。其它快照以版本检查失效。
        auto& e=entries_[current_];
        if(Matches(e,state)) {
            for(uint32_t m=0;m<state.missCount();++m) {
                const auto entry=state.misses()[m]; const auto victim=state.owners()[entry.slot];
                if(victim>=0) e.data[victim]=-1;
                e.data[entry.token]=entry.slot;
            }
            e.generation=generation;
        }
        state.CommitIndexUpdate(generation);
    }
private:
    struct Entry { sorted_du::State* state=nullptr; uint64_t generation=0; int32_t* data=nullptr; };
    static bool Matches(const Entry& e,const sorted_du::State& s) {
        return e.state==&s && e.generation==s.committed();
    }
    void Load(Entry& e,sorted_du::State& state) {
        std::memcpy(e.data,state.index(),uint64_t(capacity_)*sizeof(int32_t));
        e.state=&state; e.generation=state.committed();
    }
    uint32_t capacity_,current_=0;
    uint64_t prefetchNs_=0;
    Entry entries_[2];
};
} // namespace remote_du
