// SPDX-License-Identifier: Apache-2.0
// C5：直接执行生产Session/SharedGather；只有fixture与控制编排属于此测试。
#include "../../test/remote_du_interval_gather.h"
#include "../../host_offload/remote_du_session.h"
#include "frozen_fixture.h"
#include <fstream>
#include <condition_variable>
#include <mutex>

using namespace remote_du;
namespace bench=interval_gather_bench;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) try {
    bench::Options o; o.layers=1; o.batch=8; o.warmup=5; o.iterations=50; o.seed=41;
    std::string strategy="port_token",level="balanced",output;
    std::vector<uint32_t> cpus,siblings,pollCpus;
    uint32_t ports=4,rotation=0;
    for(int i=1;i<argc;++i) {
        const std::string flag=argv[i];
        if(flag=="--help") { std::cout<<"--strategy request_owner|port_token|shared_numa --level balanced|moderate|skewed --csv FILE\n"
            <<"--workers 7 --warmup 5 --iterations 50 --seed 41 --source-capacity 131072 --cpus CSV --sibling-cpus CSV\n"
            <<"需要Linux及4端口双context的680MiB显式hugetlb；不启动Pool/URMA。\n"; return 0; }
        if(++i>=argc) throw std::invalid_argument("missing value for "+flag);
        const std::string v=argv[i];
        if(flag=="--strategy") strategy=v;
        else if(flag=="--level") level=v;
        else if(flag=="--csv") output=v;
        else if(flag=="--workers") o.workers=std::stoul(v);
        else if(flag=="--warmup") o.warmup=std::stoul(v);
        else if(flag=="--iterations") o.iterations=std::stoul(v);
        else if(flag=="--seed") o.seed=std::stoul(v);
        else if(flag=="--port-rotation") rotation=std::stoul(v);
        else if(flag=="--store-numa-node") o.numa=std::stoi(v);
        else if(flag=="--source-capacity") o.capacity=std::stoul(v);
        else if(flag=="--cpus") for(const auto& x:bench::Split(v)) cpus.push_back(std::stoul(x));
        else if(flag=="--sibling-cpus") for(const auto& x:bench::Split(v)) siblings.push_back(std::stoul(x));
        else if(flag=="--poll-cpus") for(const auto& x:bench::Split(v)) pollCpus.push_back(std::stoul(x));
        else throw std::invalid_argument("unknown option "+flag);
    }
    bench::Check(strategy=="request_owner" || strategy=="port_token" || strategy=="shared_numa","invalid strategy");
    bench::Check(level=="balanced" || level=="moderate" || level=="skewed","invalid level");
    bench::Check(!output.empty() && o.workers>0 && o.workers<=16 && o.iterations>0 &&
        o.capacity>=16384 && o.capacity<=262144 && o.capacity%128==0,"invalid shape/output");
    bench::Check(cpus.empty() || cpus.size()==ports*o.workers,"cpus needs ports*workers entries");
    bench::Check(siblings.empty() || siblings.size()==cpus.size(),"sibling CPU shape mismatch");
    bench::Check(pollCpus.empty() || pollCpus.size()==ports,"poll-cpus needs four entries");
    auto placement=cpus;
    placement.insert(placement.end(),pollCpus.begin(),pollCpus.end());
    CheckCpuList(placement);
    std::vector<std::unique_ptr<bench::Scratch>> scratch;
    std::vector<std::unique_ptr<bench::StoreSource>> stores;
    std::vector<SharedGather::Source> sources;
    for(uint32_t p=0;p<ports;++p) {
        scratch.emplace_back(new bench::Scratch(o.numa>=0 ? "/dev/shm":""));
        stores.emplace_back(new bench::StoreSource(o,*scratch.back()));
        sources.push_back({scratch.back()->store,stores.back()->store->backingBytes(),19090+p,o.prefault});
    }
    auto replyOwner=SharedGather::Create(scratch[0]->bus,sources);
    std::vector<std::shared_ptr<SharedGather>> shared;
    std::vector<std::unique_ptr<Session>> sessions;
    std::vector<std::vector<uint8_t>> snapshots(ports);
    std::vector<std::vector<uint32_t>> counts(ports);
    std::vector<std::vector<uint32_t>> identities(ports);
    std::array<uint32_t,8> rows{0,1,2,3,4,5,6,7};
    const auto highCount=[&](uint32_t logical) {
        return level=="balanced" ? 4U:level=="moderate" ? (logical<2 ? 6U:2U):(logical<2 ? 8U:0U);
    };
    for(uint32_t p=0;p<ports;++p) {
        shared.push_back(std::make_shared<SharedGather>(scratch[0]->bus,ports,p));
        Init init{}; init.version=kSharedVersion; init.layers=1; init.requests=init.batch=8;
        init.sourceCapacity=o.capacity; init.slots=o.slots; init.tailTokens=256; init.seed=o.seed;
        ExecutionOptions options; options.concurrency=2; options.workers=o.workers;
        options.gatherPipelineBytes=strategy=="request_owner" ? 0:512*1024;
        if(strategy=="shared_numa") options.sharedGather=shared[p];
        std::vector<uint32_t> primary,helpers;
        if(!cpus.empty()) primary.assign(cpus.begin()+p*o.workers,cpus.begin()+(p+1)*o.workers);
        if(!siblings.empty()) helpers.assign(siblings.begin()+p*o.workers,siblings.begin()+(p+1)*o.workers);
        sessions.emplace_back(new Session(init,std::vector<int32_t>(8*o.slots,-1),primary,options,helpers,stores[p]->pages));
        const uint32_t logicalPort=(p+ports-rotation%ports)%ports;
        const uint32_t high=highCount(logicalPort);
        uint32_t highBefore=0;
        for(uint32_t logical=0;logical<logicalPort;++logical) highBefore+=highCount(logical);
        auto& snapshot=snapshots[p]; snapshot.resize(kPayloadOffset);
        auto* offsets=reinterpret_cast<uint32_t*>(snapshot.data()+kOffsetsOffset);
        auto* records=reinterpret_cast<Install*>(snapshot.data()+kRecordsOffset);
        offsets[0]=0;
        for(uint32_t b=0;b<8;++b) {
            const uint32_t count=b<high ? 450:150; counts[p].push_back(count);
            const uint32_t identity=b<high ? highBefore+b:16+logicalPort*8-highBefore+b-high;
            identities[p].push_back(identity);
            std::mt19937 rng(o.seed+identity*7919U);
            offsets[b+1]=offsets[b]+count;
            std::vector<int32_t> tokens(o.capacity); std::iota(tokens.begin(),tokens.end(),0);
            std::shuffle(tokens.begin(),tokens.end(),rng); tokens.resize(count); std::sort(tokens.begin(),tokens.end());
            for(uint32_t i=0;i<count;++i) records[offsets[b]+i]={tokens[i],int32_t(i),-1};
        }
        component_bench::FinishSnapshot(snapshot,counts[p]);
    }
    {
        std::ofstream mapping(output+".inputs.csv");
        bench::Check(bool(mapping),"cannot open input mapping CSV");
        mapping<<"port,batch_position,synthetic_request_id,union_misses,rotation,seed\n";
        for(uint32_t logical=0;logical<ports;++logical) {
            const auto p=(logical+rotation)%ports;
            for(uint32_t row=0;row<8;++row) mapping<<19090+p<<','<<row<<','
                <<identities[p][row]<<','<<counts[p][row]<<','<<rotation%ports<<','<<o.seed<<'\n';
        }
    }
    struct Observation { double prepare=0,ready=0; };
    std::vector<std::array<Observation,4>> observations(o.warmup+o.iterations);
    std::atomic<uint32_t> epoch{0},done{0},initialized{0}; std::atomic<bool> stop{false},failed{false};
    std::mutex completionMutex;
    std::condition_variable completion;
    Clock::time_point release;
    std::vector<std::thread> pollers;
    if(strategy=="shared_numa" && !o.warmup) {
        std::cout<<"GATHER_COUNTER_CHECKPOINT phase=warmup\n";
        for(auto& x:shared) x->Print(o.workers);
    }
    for(uint32_t p=0;p<ports;++p) pollers.emplace_back([&,p] {
        try {
            BindAndReport("gather_bench_poll",p,pollCpus.empty() ? -1:int(pollCpus[p]));
            initialized.fetch_add(1,std::memory_order_release);
            uint32_t seen=0;
            while(!stop.load(std::memory_order_acquire)) {
                const auto e=epoch.load(std::memory_order_acquire); if(e==seen) { std::this_thread::yield(); continue; }
                seen=e;
                Request request{}; request.version=kSharedVersion; request.mode=kMode;
                request.generation=e; request.batch=8;
                auto& session=*sessions[p];
                bench::Check(session.StartFrozen(0,request,rows.data(),snapshots[p].data(),shared[p]->reply()),"StartFrozen failed");
                session.StartGather(0);
                observations[e-1][p].prepare=bench::Us(release,Clock::now());
                while(!session.PollGather(0)) { if(failed.load()) return; }
                observations[e-1][p].ready=bench::Us(release,Clock::now());
                session.StartCommit(0); while(!session.PollCommit(0)) {}
                session.Finish(0);
                if(done.fetch_add(1,std::memory_order_release)+1==ports) {
                    std::lock_guard<std::mutex> lock(completionMutex); completion.notify_one();
                }
            }
        } catch(const std::exception& e) {
            std::cerr<<"GATHER_BALANCE_ERROR port="<<p<<" "<<e.what()<<'\n'; failed.store(true);
            std::lock_guard<std::mutex> lock(completionMutex); completion.notify_one();
        }
    });
    while(initialized.load(std::memory_order_acquire)!=ports && !failed.load()) std::this_thread::yield();
    for(uint32_t e=1;e<=o.warmup+o.iterations;++e) {
        done.store(0); release=Clock::now(); epoch.store(e,std::memory_order_release);
        // 观察线程不加入持续轮询配额；T_last由服务poll记录，唤醒时间不计入它。
        std::unique_lock<std::mutex> lock(completionMutex);
        if(!completion.wait_for(lock,std::chrono::seconds(30),[&] {
            return done.load(std::memory_order_acquire)==ports || failed.load();
        })) failed.store(true);
        if(failed.load()) break;
        if(strategy=="shared_numa" && (e==o.warmup || e==o.warmup+o.iterations)) {
            std::cout<<"GATHER_COUNTER_CHECKPOINT phase="<<(e==o.warmup ? "warmup":"measured")<<'\n';
            for(auto& x:shared) x->Print(o.workers);
        }
    }
    stop.store(true,std::memory_order_release); for(auto& p:pollers) p.join();
    bench::Check(!failed.load(),"poller failed");
    // 全部任务完成后的字节验收，不能只检查最后一条record。
    for(uint32_t p=0;p<ports;++p) {
        const auto* offsets=reinterpret_cast<const uint32_t*>(snapshots[p].data()+kOffsetsOffset);
        const auto* records=reinterpret_cast<const Install*>(snapshots[p].data()+kRecordsOffset);
        const auto* payload=shared[p]->reply()+kPayloadOffset;
        for(uint32_t row=0;row<8;++row) for(uint32_t i=offsets[row];i<offsets[row+1];++i)
            for(uint32_t byte=0;byte<656;++byte) bench::Check(payload[uint64_t(i)*656+byte]==bench::Value(0,row,records[i].token,byte),"payload mismatch");
    }
    std::ofstream csv(output); bench::Check(bool(csv),"cannot open output");
    csv<<"iteration,port,strategy,level,prepare_us,ready_us,io_count,payload_bytes,seed,verified\n"<<std::setprecision(12);
    for(uint32_t e=o.warmup;e<observations.size();++e) for(uint32_t p=0;p<ports;++p) {
        const auto count=std::accumulate(counts[p].begin(),counts[p].end(),0U);
        csv<<e-o.warmup<<','<<19090+p<<','<<strategy<<','<<level<<','<<observations[e][p].prepare<<','
            <<observations[e][p].ready<<','<<count<<','<<uint64_t(count)*656<<','<<o.seed<<",1\n";
    }
    csv.flush(); bench::Check(bool(csv),"CSV write failed");
    std::cout<<"GATHER_BALANCE_OK ports=4 payload_bytes=6297600 strategy="<<strategy<<" level="<<level<<std::endl;
    return 0;
} catch(const std::exception& e) { std::cerr<<"GATHER_BALANCE_ERROR "<<e.what()<<std::endl; return 1; }
