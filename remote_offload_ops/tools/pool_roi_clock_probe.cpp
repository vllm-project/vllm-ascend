// 独立 CPU 采集预检：不用 NPU/URMA，不是 Gather 性能基线。
#include "../host_offload/du_roi_profile.h"
#include <vector>
#include <ctime>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace roi = remote_du::roi;
struct Anchor {
    uint64_t before, tick, after, raw;
    static uint64_t Mono() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    Anchor():before(Mono()),tick(roi::Tick()),after(Mono()) {
        timespec t{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &t);
        raw=uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
    }
    void Write(std::ostream& out, const char* prefix) const {
        out<<",\""<<prefix<<"anchor_before_ns\":"<<before
           <<",\""<<prefix<<"anchor_tick\":"<<tick
           <<",\""<<prefix<<"anchor_after_ns\":"<<after
           <<",\""<<prefix<<"monotonic_raw_ns\":"<<raw;
    }
};
#if defined(__linux__) && defined(__aarch64__)
static int CorrelatePhases(const std::filesystem::path& dir) {
    constexpr size_t count=8, bytes=256*1024;
    // 内核预触页；录制期间不在用户态初始化目标地址，避免初始化样本冒充阶段样本。
    auto* memory=static_cast<uint64_t*>(mmap(nullptr,count*bytes,PROT_READ|PROT_WRITE,
        MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE,-1,0));
    if(memory==MAP_FAILED) return 3;
    struct Phase { uint64_t begin,end,base; } phases[count]{};
    const auto frequency=roi::Frequency();
    const Anchor begin;
    uint64_t sum=1;
    for(size_t p=0;p<count;++p) {
        std::this_thread::sleep_for(std::chrono::milliseconds(27));
        volatile uint64_t* data=memory+p*(bytes/sizeof(uint64_t));
        asm volatile("dsb sy; isb" ::: "memory");
        const auto start=roi::Tick();
        do {
            for(size_t i=0;i<bytes/sizeof(uint64_t);i+=8) {
                sum+=data[i];
                data[i]=sum+1;
            }
        } while(roi::Tick()-start < frequency*12/1000);
        asm volatile("dsb sy; isb" ::: "memory");
        const auto end=roi::Tick();
        phases[p]={start,end,reinterpret_cast<uintptr_t>(data)};
    }
    const Anchor end;
    std::ofstream ready(dir/"ready.json");
    ready<<"{\"clock\":\"cntvct\",\"pid\":"<<getpid()<<",\"main_tid\":"<<syscall(SYS_gettid)
         <<",\"helper_tid\":-1,\"frequency\":"<<frequency;
    begin.Write(ready, ""); end.Write(ready, "end_"); ready<<"}\n";
    std::ofstream rows(dir/"phases.csv");
    rows<<"phase,base,bytes,begin_tick,end_tick\n";
    for(size_t p=0;p<count;++p)
        rows<<p<<','<<phases[p].base<<','<<bytes<<','<<phases[p].begin<<','<<phases[p].end<<'\n';
    ready.close(); rows.close();
    const bool ok=ready.good() && rows.good();
    munmap(memory,count*bytes);
    return ok ? 0 : 4;
}
#endif
int main(int argc, char** argv) {
#if !defined(__linux__) || !defined(__aarch64__)
    (void)argc; (void)argv;
    return 2; // 禁止把非 ARM 的 steady_clock 当成 SPE 时钟。
#else
    if(argc==3 && std::string(argv[2])=="--phases") return CorrelatePhases(argv[1]);
    if(argc!=2) return 2;
    const std::filesystem::path dir(argv[1]);
    const auto tid=syscall(SYS_gettid);
    std::vector<uint64_t> memory(1<<20, 1);
    volatile uint64_t* data=memory.data();
    const Anchor begin;
    uint64_t sum=0;
    do {
        for(size_t i=0;i<memory.size();i+=8) {
            sum+=data[i];
            data[i]=sum+1;
        }
    } while(roi::Tick()-begin.tick < roi::Frequency()/2);
    const Anchor end;
    std::ofstream ready(dir/"ready.json");
    ready<<"{\"clock\":\"cntvct\",\"pid\":"<<getpid()<<",\"main_tid\":"<<tid
         <<",\"helper_tid\":-1,\"port\":0,\"worker\":0,\"frequency\":"<<roi::Frequency();
    begin.Write(ready, ""); end.Write(ready, "end_"); ready<<"}\n";
    std::ofstream rows(dir/"roi.csv");
    rows<<"tid,stage,begin_tick,end_tick,generation,layer,group,row,io_count,copy_only\n"
        <<tid<<",GATHER,"<<begin.tick<<','<<end.tick<<",0,0,0,0,0,1\n";
    std::ofstream(dir/"done")<<"0\n";
    return 0;
#endif
}
