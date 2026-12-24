// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace remote_du {
// 只在step边界阻塞；主worker/helper共享此门，poll永不等待。
// parked的修改与wait谓词使用同一mutex，防止检查后、入睡前丢失唤醒。
class StepGate {
public:
    void Park() {
        std::lock_guard<std::mutex> lock(mutex_);
        parked_.store(true,std::memory_order_release);
    }
    void Wake() {
        if(!parked_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            parked_.store(false,std::memory_order_release);
        }
        ready_.notify_all(); // 一次step唤醒，不是每个任务phase唤醒。
    }
    void WaitIfParked() {
        if(!parked_.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lock(mutex_);
        waiting_.fetch_add(1,std::memory_order_release);
        ready_.wait(lock,[&] { return !parked_.load(std::memory_order_acquire); });
        waiting_.fetch_sub(1,std::memory_order_release);
    }
    bool parked() const { return parked_.load(std::memory_order_acquire); }
    uint32_t waiting() const { return waiting_.load(std::memory_order_acquire); }
private:
    std::atomic<bool> parked_{false};
    std::atomic<uint32_t> waiting_{0};
    std::mutex mutex_;
    std::condition_variable ready_;
};
} // namespace remote_du
