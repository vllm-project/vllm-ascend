// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace remote_store {
constexpr uint32_t kPageTokens=128, kTokenBytes=656;
constexpr uint64_t kPageBytes=uint64_t(kPageTokens)*kTokenBytes;
constexpr uint32_t kMaxDebugPages=16;
using Handle=uint64_t;
struct Layout { uint32_t layers=1, requests=32, capacity=131072; };
struct PageRef { uint32_t region=0; uint64_t offset=0; };
struct Done { Handle handle=0; uint64_t version=0; uint32_t pages=0; };
// PUT 预留与数据完成分离：预留成功不代表目的页可读。
struct PutTarget { Handle handle=0; uint32_t layer=0,page=0; };
struct PutReservation { uint64_t id=0; std::vector<PageRef> refs; };
struct Snapshot {
    uint64_t store=0;
    Done done;
    Layout layout;
    std::string backing;
    uint64_t backingBytes=0;
    std::vector<PageRef> refs; // [layer][done.pages]，只包含可读前缀
};
// 调试副本：只读PUT_DONE前缀，允许读取尚未回收的closed请求，不用于DU绑定。
struct DebugPages {
    Done done;
    uint32_t layer=0, first=0, count=0;
    bool closed=false;
    std::vector<uint8_t> bytes;
};

// 仅在启动/新建映射时读取；wrapper通过环境传给DU子进程，不进入wire或热路径。
std::string StoreThpMode(const char* value=nullptr);
std::string DuStorePrefaultMode(const char* value=nullptr);

// Store拥有backing；普通DU映射只读，直通PUT child显式映射RW。控制面只传offset，不传进程VA。
class Mapping {
public:
    Mapping(const std::string& path,uint64_t bytes,bool create,int numaNode=-1,bool writable=false);
    ~Mapping();
    Mapping(const Mapping&)=delete;
    uint8_t* data() const { return data_; }
    const std::string& path() const { return path_; }
    uint64_t bytes() const { return bytes_; }
    // 仅冷绑定/静止点调用；offsets 为已 PUT_DONE 的 128*656B KV 页。
    // 记录本映射已建立过的系统页范围，不保证 TLB 常驻或页面不被回收。
    // 返回本次新增预触的系统页字节数（可能含页内对齐空间）。
    uint64_t PrefaultPages(const std::vector<uint64_t>& offsets,bool refresh);
    // 仅新建、可写的独占 backing 在注册长期 MR 前调用；不覆盖已有 KV。
    void PopulateForWrite();
private:
    uint8_t* data_=nullptr;
    uint64_t bytes_=0;
    std::string path_;
    std::vector<std::pair<uint64_t,uint64_t>> populated_;
    bool created_=false,writePopulated_=false;
};

class Store {
public:
    Store(std::string backing,Layout layout,uint64_t bytes,int numaNode=-1);
    uint64_t id() const { return id_; }
    Layout layout() const { return layout_; }
    const std::string& backing() const { return path_; }
    uint64_t backingBytes() const { return bytes_; }
    std::shared_ptr<Mapping> mapping() const { return mapping_; }
    // CREATE 幂等，只分配页目录；同键但容量不同失败。
    Handle Create(uint64_t ns,uint64_t request,uint32_t capacity);
    // 同层 N 页原始字节写完后返回；自动推进全部层的连续完成前缀。
    void Put(uint32_t layer,const std::vector<Handle>& handles,
        const std::vector<uint32_t>& pages,const uint8_t* data,size_t bytes);
    // writer 为连接身份；按 writer/layer 批量领取分配区。锁仅保护元数据，
    // 不覆盖 memcpy、MR 注册、URMA READ 或等待。DMA 成功排空后才能 Complete。
    PutReservation ReservePut(uint64_t writer,const std::vector<PutTarget>& targets);
    void CompletePut(uint64_t reservation,bool success);
    // 内嵌 DU 用同一把目录锁完成 PUT 并取得水位，不经过 TCP 或第二次加锁。
    std::vector<Done> CompletePutAndGetDone(uint64_t reservation,bool success,const std::vector<Handle>& handles);
    std::vector<Done> CurrentDone(const std::vector<Handle>& handles);
    // 图外有界等待；不触发发布、不改变 DU binding。
    std::vector<Done> Wait(const std::vector<Handle>& handles,
        const std::vector<uint32_t>& pages,uint32_t timeoutMs);
    Snapshot Get(Handle handle,uint64_t version);
    DebugPages DebugRead(Handle handle,uint32_t layer,uint32_t first,uint32_t count,uint64_t version=0);
    // Lease 防止有 DU binding 时关闭请求；0 delta 仅检查指定快照。
    void Lease(Handle handle,uint64_t version,int delta);
    void Close(const std::vector<Handle>& handles);
private:
    struct Request {
        uint32_t capacity=0,pageCapacity=0,prefix=0,leases=0,pending=0;
        bool closed=false;
        std::vector<PageRef> refs;
        std::vector<uint8_t> ready;
        std::vector<uint32_t> layerPrefix,versions;
    };
    Request& Find(Handle handle);
    uint32_t VersionPages(Request& r,uint64_t version);
    void CompletePutLocked(uint64_t reservation,bool success);
    std::vector<Done> CurrentDoneLocked(const std::vector<Handle>& handles);
    Layout layout_;
    std::string path_;
    uint64_t bytes_,id_,nextHandle_=1;
    std::shared_ptr<Mapping> mapping_;
    std::vector<uint64_t> nextByLayer_;
    struct AllocationRange { uint64_t next=0,end=0; };
    std::map<uint64_t,std::vector<AllocationRange>> writerRanges_;
    std::map<uint64_t,std::vector<PutTarget>> puts_;
    uint64_t nextPut_=1;
    uint64_t pagesPerLayer_;
    std::map<std::pair<uint64_t,uint64_t>,Handle> keys_;
    std::map<Handle,Request> requests_;
    std::mutex mutex_;
    std::condition_variable changed_;
};
} // namespace remote_store
