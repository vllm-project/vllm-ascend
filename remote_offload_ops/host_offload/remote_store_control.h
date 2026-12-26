// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_kv_store.h"
#include "../aiv_urma/remote_store_protocol.h"
#include <atomic>
#include <future>
#include <thread>

namespace remote_store {
// 图外客户端。实例身份由 OPEN 固定，后续 RPC 均带身份防止服务重启后误读。
class Client {
public:
    explicit Client(std::string endpoint,uint64_t expected=0,std::shared_ptr<Store> local={});
    const std::shared_ptr<Store>& local() const { return local_; }
    uint64_t id() const { return id_; }
    Layout layout() const { return layout_; }
    uint64_t features() const { return features_; }
    Handle Create(uint64_t ns,uint64_t key,uint32_t capacity);
    void Put(uint32_t layer,const std::vector<Handle>& handles,const std::vector<uint32_t>& pages,
        const uint8_t* bytes,size_t size);
    PutReservation ReservePut(uint64_t writer,const std::vector<PutTarget>& targets);
    void CompletePut(uint64_t reservation,bool success);
    std::vector<Done> CompletePutAndGetDone(uint64_t reservation,bool success,const std::vector<Handle>& handles);
    std::pair<std::string,uint64_t> Backing();
    std::vector<Done> CurrentDone(const std::vector<Handle>& handles);
    std::vector<Done> Wait(const std::vector<Handle>& handles,const std::vector<uint32_t>& pages,uint32_t timeoutMs=30000);
    Snapshot Get(Handle handle,uint64_t version);
    DebugPages DebugRead(Handle handle,uint32_t layer,uint32_t first,uint32_t count,uint64_t version=0);
    void Lease(Handle handle,uint64_t version,int delta);
    void Close(const std::vector<Handle>& handles);
private:
    std::vector<uint8_t> Call(Op op,const Writer& body,uint32_t timeoutMs=30000,
        const uint8_t* payload=nullptr,size_t payloadBytes=0);
    std::string endpoint_;
    uint64_t id_=0;
    uint64_t features_=0;
    Layout layout_;
    std::shared_ptr<Store> local_;
};

// 多控制客户端并行：等待 PUT_DONE 不阻止另一客户端 PUT。
class ControlServer {
public:
    ControlServer(Store& store,const std::string& bindIp,uint16_t port,bool traceLifecycle=false);
    ~ControlServer();
    uint16_t port() const { return port_; }
    void Stop();
private:
    void Serve();
    void Handle(int fd);
    void Trace(uint64_t rpc,const char* phase,Op op,const std::string& detail={});
    Store& store_;
    int listener_=-1;
    uint16_t port_=0;
    bool traceLifecycle_=false;
    std::atomic<uint64_t> nextRpc_{1};
    std::atomic<bool> stop_{false};
    std::thread thread_;
    std::vector<std::future<void>> workers_;
};
} // namespace remote_store
