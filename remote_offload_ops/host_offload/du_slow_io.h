// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <unistd.h>

namespace remote_du {
inline uint64_t IoNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool SlowIoCount(uint32_t count) { return count>=3000 && count<=4000; }
struct GatherSpan { uint64_t begin=0,end=0; };
struct GatherTiming {
    uint64_t metadataNs=0,dispatch=0,ready=0,begin=0,end=0;
    uint64_t workerMaxNs=0,startDelayMaxNs=0,lastBegin=0;
    uint32_t lastWorker=0,lastRequest=0,lastRow=0;
};

// 仅Host诊断，不进入wire/注册内存。poll单写、日志线程单读；满队列丢日志，绝不等待。
// 在poll绑单核之前创建，避免日志线程自动继承poll的单核亲和性。
class SlowIoTrace {
public:
    explicit SlowIoTrace(int pollCpu): pollCpu_(pollCpu),thread_([this]{ Run(); }) {
        std::fprintf(stderr,"KVGET_SLOW_CONFIG op=GATHER_ONLY,AUTO_GATHER io_min=3000 io_max=4000 total_gt_us=200 "
            "queue_capacity=256 pid=%d session_ns=%llu poll_cpu=%d\n",pid_,(unsigned long long)session_,pollCpu_);
    }
    ~SlowIoTrace() {
        stop_.store(true,std::memory_order_release);
        thread_.join();
        std::fprintf(stderr,"KVGET_SLOW_SUMMARY pid=%d session_ns=%llu selected=%llu dropped=%llu\n",
            pid_,(unsigned long long)session_,(unsigned long long)selected_,(unsigned long long)dropped_);
    }
    void Observe(uint32_t slot,uint64_t generation,uint64_t firstSeen=0) {
        auto& s=seen_[slot];
        if(s.generation!=generation) s={generation,firstSeen ? firstSeen:IoNow()};
    }
    uint64_t FirstSeen(uint32_t slot) const { return seen_[slot].time; }
    void Accept(uint32_t id,uint32_t slot,uint32_t layer,uint32_t group,uint32_t batch,
        uint32_t count,bool copyOnly,bool automatic=false) {
        auto& r=active_[id]; r={};
        if(!copyOnly || !SlowIoCount(count)) return;
        r.generation=seen_[slot].generation; r.seen=seen_[slot].time; r.accepted=IoNow();
        r.layer=layer; r.group=group; r.batch=batch; r.count=count;
        r.automatic=automatic;
    }
    bool enabled(uint32_t id) const { return active_[id].generation!=0; }
    void Posted(uint32_t id,uint64_t begin,uint64_t end,bool final,const GatherTiming& gather) {
        auto& r=active_[id]; if(!r.generation) return;
        r.postNs+=end-begin;
        if(final) { r.postBegin=begin; r.postEnd=end; r.gather=gather; }
    }
    void Cqe(uint32_t id) {
        auto& r=active_[id]; if(!r.generation) return;
        r.cqe=IoNow();
        if(r.cqe-r.seen>200000) {
            ++selected_;
            const auto head=head_.load(std::memory_order_relaxed);
            if(head-tail_.load(std::memory_order_acquire)==queue_.size()) ++dropped_;
            else { queue_[head%queue_.size()]=r; head_.store(head+1,std::memory_order_release); }
        }
        r.generation=0;
    }
private:
    struct Seen { uint64_t generation=0,time=0; };
    struct Record {
        uint64_t generation=0,seen=0,accepted=0,postBegin=0,postEnd=0,postNs=0,cqe=0;
        uint32_t layer=0,group=0,batch=0,count=0;
        bool automatic=false;
        GatherTiming gather;
    };
    static double Us(uint64_t ns) { return ns/1000.0; }
    void Print(const Record& r) {
        const auto& g=r.gather;
        const uint64_t bytes=uint64_t(r.count)*656,window=g.end-g.begin;
        std::fprintf(stderr,"KVGET_SLOW_ONLINE op=%s pid=%d session_ns=%llu generation=%llu layer=%u group=%u "
            "requests=%u io_count=%u payload_bytes=%llu poll_cpu=%d "
            "total_us=%.3f reply_us=%.3f queue_us=%.3f metadata_copy_us=%.3f "
            "dispatch_us=%.3f worker_start_us=%.3f gather_window_us=%.3f gather_GBps=%.3f "
            "gather_observe_us=%.3f reply_prepare_us=%.3f final_post_us=%.3f post_calls_us=%.3f "
            "cq_observe_us=%.3f worker_max_us=%.3f worker_start_max_us=%.3f "
            "last_worker=%u last_request=%u last_row=%u last_worker_start_us=%.3f last_worker_gather_us=%.3f\n",
            r.automatic ? "AUTO_GATHER":"GATHER_ONLY",pid_,(unsigned long long)session_,(unsigned long long)r.generation,r.layer,r.group,r.batch,r.count,
            (unsigned long long)bytes,pollCpu_,
            Us(r.cqe-r.seen),Us(r.cqe-r.accepted),Us(r.accepted-r.seen),Us(g.metadataNs),
            Us(g.dispatch-r.accepted),Us(g.begin-g.dispatch),Us(window),window ? double(bytes)/window : 0,
            Us(g.ready-g.end),Us(r.postBegin-g.ready),Us(r.postEnd-r.postBegin),Us(r.postNs),
            Us(r.cqe-r.postEnd),Us(g.workerMaxNs),Us(g.startDelayMaxNs),g.lastWorker,g.lastRequest,g.lastRow,
            Us(g.lastBegin-g.dispatch),Us(g.end-g.lastBegin));
    }
    void Run() {
        for(;;) {
            const auto tail=tail_.load(std::memory_order_relaxed);
            if(tail!=head_.load(std::memory_order_acquire)) {
                // 先释放队列槽，再执行可能阻塞的stdio。数据不再被poll访问。
                const auto record=queue_[tail%queue_.size()];
                tail_.store(tail+1,std::memory_order_release); Print(record);
            } else if(stop_.load(std::memory_order_acquire)) {
                if(tail==head_.load(std::memory_order_acquire)) break;
            } else std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    int pollCpu_;
    const int pid_=int(getpid());
    const uint64_t session_=IoNow();
    std::array<Seen,8> seen_{};
    std::array<Record,2> active_{};
    std::array<Record,256> queue_{};
    alignas(128) std::atomic<uint64_t> head_{0};
    alignas(128) std::atomic<uint64_t> tail_{0};
    uint64_t selected_=0,dropped_=0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};
} // namespace remote_du
