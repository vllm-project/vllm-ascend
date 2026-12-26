// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sorted_du.h"
#include "cpu_placement.h"
#include "du_step_gate.h"
#include "du_roi_profile.h"
#include <atomic>
#include <array>
#include <chrono>
#include <exception>
#include <thread>

namespace remote_du {
// 前四项串行相邻，和等于Classify总时长；后两项属于并行helper，不能再相加。
using ClassifyDetail = std::array<uint64_t,6>;
inline uint64_t ClassifyNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// 一主一辅，最多一笔在途任务；CPU 私有 mailbox，不参与 URMA/generation 协议。
class MergeSibling {
public:
    explicit MergeSibling(int cpu=-1,uint32_t worker=0,bool detail=false,StepGate* gate=nullptr,
        roi::Buffer* profile=nullptr):gate_(gate),profile_(profile) {
        thread_=std::thread([this,cpu,worker,detail] {
            try { BindAndReport("du_merge",worker,cpu); }
            catch (...) { failure_=std::current_exception(); }
            if(profile_) profile_->Register();
            ready_.store(true,std::memory_order_release);
            if(detail) Run<true>(); else Run<false>();
        });
        while (!ready_.load(std::memory_order_acquire)) {}
        if (failure_) { Stop(); std::rethrow_exception(failure_); }
    }
    ~MergeSibling() { Stop(); }
    MergeSibling(const MergeSibling&)=delete;
    void Submit(sorted_du::State& state,const int32_t* topk,sorted_du::MissPlan& plan,uint64_t start=0,
        const roi::Info* info=nullptr,const uint32_t* lengths=nullptr) {
        state_=&state; topk_=topk; plan_=&plan;
        lengths_=lengths;
        start_=start;
        if(profile_ && info) profile_->current=*info;
        submitted_.store(++ticket_,std::memory_order_release);
    }
    uint32_t Wait() {
        while (completed_.load(std::memory_order_acquire)!=ticket_) {}
        return count_;
    }
    // Wait的acquire之后读取，下一次Submit前复制；不新增原子或握手。
    uint64_t startDelayNs() const { return startDelay_; }
    uint64_t mergeNs() const { return merge_; }
private:
    template<bool Detail> void Run() {
        uint64_t seen=0;
        while (!stop_.load(std::memory_order_relaxed)) {
            if(gate_) gate_->WaitIfParked();
            if(stop_.load(std::memory_order_relaxed)) break;
            const uint64_t ticket=submitted_.load(std::memory_order_acquire);
            if (ticket==seen) continue;
            {
                roi::Scope scope(profile_,roi::MERGE_HELPER);
                if constexpr(Detail) {
                    const auto begin=ClassifyNow();
                    count_=state_->MergeQueries(topk_,1,*plan_,lengths_);
                    const auto end=ClassifyNow();
                    startDelay_=begin-start_; merge_=end-begin;
                } else count_=state_->MergeQueries(topk_,1,*plan_,lengths_);
            }
            seen=ticket; completed_.store(ticket,std::memory_order_release);
        }
    }
    void Stop() {
        stop_.store(true,std::memory_order_relaxed);
        if(gate_) gate_->Wake();
        if (thread_.joinable()) thread_.join();
    }
    StepGate* gate_;
    roi::Buffer* profile_;
    // 分离主线程写入的描述符与 helper 写入的结果，避免轮询同一条 cache line。
    alignas(128) std::atomic<uint64_t> submitted_{0};
    sorted_du::State* state_=nullptr;
    const int32_t* topk_=nullptr;
    const uint32_t* lengths_=nullptr;
    sorted_du::MissPlan* plan_=nullptr;
    uint64_t ticket_=0;
    uint64_t start_=0;
    alignas(128) std::atomic<uint64_t> completed_{0};
    uint32_t count_=0;
    uint64_t startDelay_=0,merge_=0;
    alignas(128) std::atomic<bool> stop_{false},ready_{false};
    std::exception_ptr failure_;
    std::thread thread_;
};
} // namespace remote_du
