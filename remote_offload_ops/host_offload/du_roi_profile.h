// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

namespace remote_du::roi {
// CPU 私有诊断，不注册给设备。仅线程启动/退出做文件和系统调用。
inline uint64_t Tick() {
#if defined(__aarch64__) && defined(__linux__)
    uint64_t value; asm volatile("isb; mrs %0, cntvct_el0" : "=r"(value) :: "memory"); return value;
#else
    return std::chrono::steady_clock::now().time_since_epoch().count();
#endif
}
inline uint64_t Frequency() {
#if defined(__aarch64__) && defined(__linux__)
    uint64_t value; asm volatile("mrs %0, cntfrq_el0" : "=r"(value)); return value;
#else
    return uint64_t(std::chrono::steady_clock::period::den)/std::chrono::steady_clock::period::num;
#endif
}
enum Stage { FULL_PREPARE, CLASSIFY_UNION, HELPER_WAIT, MERGE_HELPER, GATHER, COMMIT_PREFETCH };
inline const char* Name(Stage s) {
    constexpr const char* names[]={"FULL_PREPARE","CLASSIFY_UNION","HELPER_WAIT","MERGE_HELPER","GATHER","COMMIT_PREFETCH"};
    return names[s];
}
struct Info { uint64_t generation=0; uint32_t layer=0,group=0,row=0,ioCount=0,copyOnly=0,commandPort=0; };
struct Record { uint64_t begin,end; Info info; Stage stage; };
struct alignas(128) Buffer {
    static constexpr size_t kCapacity=65536;
    std::unique_ptr<Record[]> records{new Record[kCapacity]{}};
    size_t count=0,dropped=0;
    uint64_t tid=0;
    Info current{};
    Buffer() {
        // 在建链前触页，避免把记录区首次缺页计入被测请求。
        auto* pages=reinterpret_cast<volatile unsigned char*>(records.get());
        for(size_t offset=0;offset<kCapacity*sizeof(Record);offset+=4096) pages[offset]=0;
    }
    void Register() {
#ifdef __linux__
        tid=uint64_t(syscall(SYS_gettid));
#else
        tid=uint64_t(getpid()); // 仅本地 CPU 验证，不用于 SPE 关联。
#endif
    }
};
class Scope {
public:
    Scope(Buffer* b,Stage s):buffer_(b),stage_(s),begin_(b ? Tick():0) {}
    ~Scope() {
        if(!buffer_) return;
        const auto end=Tick();
        if(buffer_->count<Buffer::kCapacity)
            buffer_->records[buffer_->count++]={begin_,end,buffer_->current,stage_};
        else ++buffer_->dropped;
    }
private:
    Buffer* buffer_; Stage stage_; uint64_t begin_;
};
class Capture {
public:
    Capture(const std::string& root,uint32_t port,uint32_t worker):worker_(worker) {
        static std::atomic<uint64_t> serial{0};
        directory_=std::filesystem::path(root)/(std::to_string(getpid())+"-"+std::to_string(++serial));
        std::filesystem::create_directories(directory_);
        port_=port;
    }
    Buffer main,helper;
    uint32_t worker() const { return worker_; }
    void Region(const char* name,const void* base,size_t bytes) {
        std::ofstream out(directory_/"regions.csv",std::ios::app);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<name<<','<<reinterpret_cast<uintptr_t>(base)<<','<<bytes<<'\n';
    }
    void Start() {
        const auto temp=directory_/"ready.tmp";
        {
            std::ofstream out(temp); out.exceptions(std::ios::badbit|std::ios::failbit);
            const auto before=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const auto tick=Tick();
            const auto after=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            out<<"{\"pid\":"<<getpid()<<",\"port\":"<<port_<<",\"worker\":"<<worker_
               <<",\"anchor_before_ns\":"<<before<<",\"anchor_tick\":"<<tick<<",\"anchor_after_ns\":"<<after
               <<",\"main_tid\":"<<main.tid<<",\"helper_tid\":"<<helper.tid
               <<",\"frequency\":"<<Frequency()<<",\"clock\":\""
#if defined(__aarch64__) && defined(__linux__)
               <<"cntvct"
#else
               <<"steady_test_only"
#endif
               <<"\"}\n";
        }
        std::filesystem::rename(temp,directory_/"ready.json");
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(60);
        while(!std::filesystem::exists(directory_/"enabled")) {
            if(std::filesystem::exists(directory_/"failed")) throw std::runtime_error("ROI perf startup failed; see runner log");
            if(std::chrono::steady_clock::now()>deadline) throw std::runtime_error("ROI perf startup timed out (run profile_pool_inference.py)");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    // 调用者已经 join 主/辅线程；先落盘再 done，绝不在 worker 热路径输出。
    void Finish() noexcept {
        if(finished_) return;
        finished_=true;
        try {
            std::ofstream out(directory_/"roi.csv"); out.exceptions(std::ios::badbit|std::ios::failbit);
            out<<"tid,stage,begin_tick,end_tick,generation,layer,group,row,io_count,copy_only,command_port\n";
            for(const auto* b:{&main,&helper}) for(size_t i=0;i<b->count;++i) {
                const auto& r=b->records[i]; const auto& x=r.info;
                out<<b->tid<<','<<Name(r.stage)<<','<<r.begin<<','<<r.end<<','<<x.generation<<','
                   <<x.layer<<','<<x.group<<','<<x.row<<','<<x.ioCount<<','<<x.copyOnly<<','
                   <<(x.commandPort ? x.commandPort:port_)<<'\n';
            }
            out.close();
            std::ofstream done(directory_/"done"); done.exceptions(std::ios::badbit|std::ios::failbit);
            done<<main.dropped+helper.dropped<<'\n';
        } catch(const std::exception& e) { std::fprintf(stderr,"DU_ROI_DUMP_FAILED %s\n",e.what()); }
    }
private:
    std::filesystem::path directory_;
    uint32_t worker_,port_;
    bool finished_=false;
};
} // namespace remote_du::roi
