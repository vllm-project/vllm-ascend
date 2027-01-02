// SPDX-License-Identifier: Apache-2.0
// 当前生产 Session 的 CPU 性能回归；不链接历史 reference，不模拟 URMA 完成延迟。
#include "../host_offload/remote_du_session.h"
#include "../host_offload/probe_memory.h"
#include "remote_du_interval_gather.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <cmath>

using namespace remote_du;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
static constexpr const char* kIndexPrefetch = REMOTE_DU_BENCH_INDEX_PREFETCH ? "on" : "off";
static double Us(Time a, Time b) { return std::chrono::duration<double,std::micro>(b-a).count(); }
static void Require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static std::vector<uint32_t> List(const std::string& s) {
    std::stringstream in(s); std::string item; std::vector<uint32_t> out;
    while (std::getline(in,item,',')) out.push_back(std::stoul(item));
    return out;
}
struct Options {
    uint32_t batch=32, workers=32, concurrency=2, layers=1, capacity=131072, slots=8192;
    uint32_t warmup=5, iterations=20, unionTokens=3072, seed=7;
    int mainCpu=-1;
    bool classify=false;
    std::string execution="production_async";
    std::vector<uint32_t> misses{100,500,1000,2048}, cpus, siblings;
    std::string csv="remote_du_bench.csv";
    std::string indexMemory="default",l3Device="/dev/hisi_soc_cache_mgmt";
};
struct Frame {
    std::vector<int32_t> topk;
    std::vector<Install> expected;
};
struct Sample {
    uint32_t step, layer, group, requests;
    double prepare=0,gather=0,commit=0,groupReady=0,groupTotal=0,batchReady=0,batchTotal=0;
    double classifyMean=0,classifyMax=0;
    double batchPrepare=0,batchGather=0,batchCommit=0;
};

// 独立状态只用于预生成持续 miss 的合法 trace；生成结束后销毁，不预热被测 Session。
static std::vector<Frame> Trace(const Options& o,uint32_t misses,const std::vector<int32_t>& initial) {
    std::mt19937 rng(o.seed+misses);
    std::vector<std::unique_ptr<sorted_du::State>> states;
    for (uint32_t i=0;i<o.layers*o.batch;++i)
        states.emplace_back(new sorted_du::State({initial.begin()+uint64_t(i)*o.slots,
            initial.begin()+uint64_t(i+1)*o.slots},o.capacity));
    std::vector<Frame> frames((o.warmup+o.iterations)*o.layers);
    std::vector<uint8_t> seen(o.capacity);
    sorted_du::MissPlan plan;
    for (size_t f=0;f<frames.size();++f) {
        auto& frame=frames[f]; frame.topk.resize(o.batch*4*kTopk);
        frame.expected.reserve(o.batch*misses);
        for (uint32_t r=0;r<o.batch;++r) {
            auto& state=*states[(f%o.layers)*o.batch+r];
            auto residents=state.owners();
            std::fill(seen.begin(),seen.end(),0);
            for (auto token:residents) seen[token]=1;
            std::shuffle(residents.begin(),residents.end(),rng);
            std::vector<int32_t> tokens(residents.begin(),residents.begin()+o.unionTokens-misses);
            for (uint32_t m=0;m<misses;) {
                const uint32_t token=rng()%o.capacity;
                if (seen[token]) continue;
                seen[token]=1; tokens.push_back(int32_t(token)); ++m;
            }
            std::shuffle(tokens.begin(),tokens.end(),rng);
            auto* topk=frame.topk.data()+r*4*kTopk;
            // 四个重叠窗口覆盖整个 union；每路恰好2048个唯一、递增的token。
            for (uint32_t q=0;q<4;++q) {
                std::copy_n(tokens.begin()+(o.unionTokens-kTopk)*q/3,kTopk,topk+q*kTopk);
                std::sort(topk+q*kTopk,topk+(q+1)*kTopk);
            }
            const auto na=state.MergeQueries(topk,0,plan),nb=state.MergeQueries(topk,1,plan);
            state.ClassifyMerged(na,nb,plan); state.AllocateMissSlots();
            Require(state.missCount()==misses,"trace union miss mismatch");
            for (uint32_t m=0;m<misses;++m) {
                const auto e=state.misses()[m];
                frame.expected.push_back({e.token,e.slot,state.owners()[e.slot]});
            }
            state.CommitIndexUpdate(f+1);
        }
    }
    return frames;
}

static void Verify(Session& session,const Options& o,uint32_t misses,uint32_t group,const Response& response,
                   uint32_t layer,const Frame& frame,const uint8_t* reply) {
    const auto count=std::min(16U,o.batch-group*16);
    Require(!response.status && response.missCount==count*misses,"production union miss mismatch");
    const auto* offsets=reinterpret_cast<const uint32_t*>(reply+kOffsetsOffset);
    const auto* records=reinterpret_cast<const Install*>(reply+kRecordsOffset);
    const auto* plans=reinterpret_cast<const uint32_t*>(reply+kPlanOffsetsOffset);
    const auto* routes=reinterpret_cast<const uint32_t*>(reply+response.routesOffset);
    uint8_t bytes[kTokenBytes];
    for (uint32_t r=0;r<count;++r) {
        const uint32_t row=group*16+r;
        Require(offsets[r]==r*misses && offsets[r+1]==(r+1)*misses,"request offsets mismatch");
        for (uint32_t m=0;m<misses;++m) {
            const auto& actual=records[r*misses+m]; const auto& expected=frame.expected[row*misses+m];
            Require(std::memcmp(&actual,&expected,sizeof(Install))==0,"install record mismatch");
            Require(session.owners(layer,row)[actual.slot]==actual.token,"commit mismatch");
            FillToken(bytes,row,layer,actual.token,o.seed);
            Require(std::memcmp(reply+kPayloadOffset+uint64_t(r*misses+m)*kTokenBytes,bytes,kTokenBytes)==0,
                    "656B payload mismatch");
        }
        if (!misses) continue; // 生产零miss跳过Gather，不读取未发布routes。
        std::vector<bool> installed(misses);
        for (uint32_t q=0;q<4;++q) {
            uint32_t cursor=plans[r*5+q];
            const auto* topk=frame.topk.data()+(row*4+q)*kTopk;
            for (uint32_t k=0;k<kTopk;++k) {
                const auto* begin=records+r*misses;
                const auto* e=std::lower_bound(begin,begin+misses,topk[k],
                    [](const Install& x,int32_t token) { return x.token<token; });
                if (e==begin+misses || e->token!=topk[k]) continue;
                const uint32_t ordinal=uint32_t(e-begin);
                Require(cursor<plans[r*5+q+1] && routes[cursor++]==(ordinal|(installed[ordinal]?0:kInstallBit)),
                        "query route/install ownership mismatch");
                installed[ordinal]=true;
            }
            Require(cursor==plans[r*5+q+1],"query route count mismatch");
        }
        for (bool written:installed) Require(written,"miss has no installer");
    }
}

static std::vector<Sample> Run(const Options& o,uint32_t misses) {
    Init init{}; init.version=kVersion; init.requests=init.batch=o.batch; init.layers=o.layers;
    init.sourceCapacity=o.capacity; init.slots=o.slots; init.tailTokens=256; init.seed=o.seed;
    std::vector<int32_t> initial(uint64_t(o.layers)*o.batch*o.slots),tokens(o.capacity);
    std::mt19937 rng(o.seed); std::iota(tokens.begin(),tokens.end(),0);
    for (uint32_t r=0;r<o.layers*o.batch;++r) {
        std::shuffle(tokens.begin(),tokens.end(),rng);
        std::copy_n(tokens.begin(),o.slots,initial.begin()+uint64_t(r)*o.slots);
    }
    std::cout<<"POOL_CPU_PREPARE misses="<<misses<<" source_bytes="
             <<uint64_t(o.layers)*o.batch*o.capacity*kTokenBytes<<std::endl;
    const auto frames=Trace(o,misses,initial);
    host_probe::Memory index;
    const size_t elements=size_t(o.layers)*o.batch*o.capacity;
    if(o.indexMemory!="default") {
        index.Allocate(elements*sizeof(int32_t),o.indexMemory=="l3",o.l3Device);
        std::cout<<"POOL_CPU_INDEX memory="<<o.indexMemory<<" logical_bytes="<<elements*sizeof(int32_t)
                 <<" allocation_bytes="<<index.bytes()<<" address="<<index.data()<<std::endl;
    }
    Session session(init,initial,o.cpus,ExecutionOptions{o.concurrency,o.workers,o.classify,false},o.siblings,
        {},{},static_cast<int32_t*>(index.data()),elements);
    const uint32_t groups=(o.batch+15)/16;
    // 每组一个区域，即使concurrency=1也不覆盖另一个组的验证数据。
    std::vector<uint8_t> replies(uint64_t(groups)*kReplyStride);
    std::vector<uint64_t> applied(o.layers*o.batch);
    std::vector<Sample> samples; samples.reserve(o.iterations*o.layers*groups);
    for (size_t f=0;f<frames.size();++f) {
        const uint32_t layer=f%o.layers,step=f/o.layers;
        std::array<Request,2> requests{};
        std::array<std::array<Descriptor,16>,2> descriptors{};
        std::array<Sample,2> rows{};
        std::array<Response,2> responses{};
        std::array<Time,2> started{},prepared{},gathered{},finished{};
        std::array<uint32_t,2> phase{},contextGroup{};
        for (uint32_t g=0;g<groups;++g) {
            auto& r=requests[g]; r.version=kVersion; r.mode=kMode; r.generation=f*groups+g+1;
            r.layer=layer; r.group=g; r.batch=std::min(16U,o.batch-g*16); r.payloadBytes=r.batch*4*kTopk*4;
            rows[g]=Sample{step,layer,g,r.batch};
            for (uint32_t b=0;b<r.batch;++b) {
                descriptors[g][b].requestHandle=g*16+b+1;
                descriptors[g][b].appliedGeneration=applied[layer*o.batch+g*16+b];
            }
        }
        const auto begin=Clock::now(); uint32_t next=0,done=0;
        Time barrierPrepared{},barrierGathered{},barrierFinished{};
        if(o.execution=="phased") {
            // 只在测试控制线程增加批次屏障；每个Poll成功后不重复调用。
            for(uint32_t id=0;id<groups;++id) {
                started[id]=Clock::now();
                Require(session.Start(id,requests[id],descriptors[id].data(),
                    frames[f].topk.data()+id*16*4*kTopk,replies.data()+id*kReplyStride),"Start rejected");
                phase[id]=1;
            }
            uint32_t ready=0;
            while(ready<groups) for(uint32_t id=0;id<groups;++id)
                if(phase[id]==1 && session.PollPrepare(id)) {
                    prepared[id]=Clock::now(); phase[id]=2; ++ready;
                }
            barrierPrepared=Clock::now();
            if(misses) {
                for(uint32_t id=0;id<groups;++id) session.StartGather(id);
                ready=0;
                while(ready<groups) for(uint32_t id=0;id<groups;++id)
                    if(phase[id]==2 && session.PollGather(id)) {
                        gathered[id]=Clock::now(); phase[id]=3; ++ready;
                    }
                barrierGathered=Clock::now();
            } else {
                barrierGathered=barrierPrepared;
                for(uint32_t id=0;id<groups;++id) { gathered[id]=prepared[id]; phase[id]=3; }
            }
            for(uint32_t id=0;id<groups;++id) session.StartCommit(id);
            ready=0;
            while(ready<groups) for(uint32_t id=0;id<groups;++id)
                if(phase[id]==3 && session.PollCommit(id)) {
                    finished[id]=Clock::now(); responses[id]=session.response(id);
                    for(uint32_t b=0;b<requests[id].batch;++b) {
                        const double us=session.classifyNs(id,b)/1000.;
                        rows[id].classifyMean+=us/requests[id].batch;
                        rows[id].classifyMax=std::max(rows[id].classifyMax,us);
                    }
                    session.Finish(id); phase[id]=4; ++ready;
                }
            barrierFinished=Clock::now();
            done=groups;
        }
        while (done<groups) {
            for (uint32_t id=0;id<o.concurrency;++id) {
                if (!phase[id] && next<groups) {
                    const uint32_t g=next++; contextGroup[id]=g; started[g]=Clock::now();
                    Require(session.Start(id,requests[g],descriptors[g].data(),
                        frames[f].topk.data()+g*16*4*kTopk,replies.data()+g*kReplyStride),"Start rejected");
                    phase[id]=1;
                }
                const uint32_t g=contextGroup[id];
                if (phase[id]==1 && session.PollPrepare(id)) {
                    prepared[g]=Clock::now();
                    if (misses) { session.StartGather(id); phase[id]=2; }
                    else { gathered[g]=prepared[g]; session.StartCommit(id); phase[id]=3; }
                }
                if (phase[id]==2 && session.PollGather(id)) {
                    gathered[g]=Clock::now(); session.StartCommit(id); phase[id]=3;
                }
                if (phase[id]==3 && session.PollCommit(id)) {
                    finished[g]=Clock::now();
                    responses[g]=session.response(id);
                    // 只读少量完成统计，不在另一个组仍运行时做payload/route验证。
                    for (uint32_t b=0;b<requests[g].batch;++b) {
                        const double us=session.classifyNs(id,b)/1000.;
                        rows[g].classifyMean+=us/requests[g].batch;
                        rows[g].classifyMax=std::max(rows[g].classifyMax,us);
                    }
                    session.Finish(id); phase[id]=0; ++done;
                }
            }
        }
        auto ready=gathered[0],end=finished[0];
        for (uint32_t g=0;g<groups;++g) { ready=std::max(ready,gathered[g]); end=std::max(end,finished[g]); }
        for (uint32_t g=0;g<groups;++g) {
            Require(responses[g].missCount==requests[g].batch*misses,"measured union miss mismatch");
            const auto* offsets=reinterpret_cast<const uint32_t*>(replies.data()+g*kReplyStride+kOffsetsOffset);
            for(uint32_t r=0;r<requests[g].batch;++r)
                Require(offsets[r+1]-offsets[r]==misses,"measured per-request miss mismatch");
            auto& row=rows[g]; row.prepare=Us(started[g],prepared[g]); row.gather=Us(prepared[g],gathered[g]);
            row.commit=Us(gathered[g],finished[g]); row.groupReady=Us(started[g],gathered[g]);
            row.groupTotal=Us(started[g],finished[g]); row.batchReady=Us(begin,ready); row.batchTotal=Us(begin,end);
            if(o.execution=="phased") {
                row.batchPrepare=Us(begin,barrierPrepared); row.batchGather=Us(barrierPrepared,barrierGathered);
                row.batchCommit=Us(barrierGathered,barrierFinished); row.batchTotal=Us(begin,barrierFinished);
            }
            if (step>=o.warmup) samples.push_back(row);
            for (uint32_t b=0;b<requests[g].batch;++b) applied[layer*o.batch+g*16+b]=requests[g].generation;
        }
        // 每case最后一轮完整校验，位于所有计时之后，不逐轮预热下一轮的KV/索引。
        if (f+1==frames.size()) for (uint32_t g=0;g<groups;++g)
            Verify(session,o,misses,g,responses[g],layer,frames[f],replies.data()+g*kReplyStride);
    }
    return samples;
}

static double Quantile(std::vector<double> v,double q) {
    std::sort(v.begin(),v.end()); const double index=q*(v.size()-1);
    const size_t lo=size_t(index),hi=size_t(std::ceil(index));
    return v[lo]+(v[hi]-v[lo])*(index-lo);
}
int main(int argc,char** argv) try {
    for(int i=1;i<argc;++i) if(std::string(argv[i])=="--experiment") {
        Require(i+1<argc,"missing --experiment value");
        if(std::string(argv[i+1])=="interval-gather") return interval_gather_bench::Run(argc,argv);
        throw std::invalid_argument("experiment must be interval-gather; omit for the original DU benchmark");
    }
    Options o;
    std::cout<<"REPRODUCE_COMMAND:";
    for (int i=0;i<argc;++i) { std::cout<<" '"; for (char c:std::string(argv[i])) std::cout<<(c=='\''?"'\\''":std::string(1,c)); std::cout<<"'"; }
    std::cout<<std::endl;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--help") {
            std::cout<<"--bs 32 --workers 32 --concurrency 2 --layers 1 --source-capacity 131072 --slots 8192\n"
                     <<"区间回填实验：--experiment interval-gather --help（真实Store/生产Gather，无URMA）\n"
                     <<"--union-tokens 3072 --misses 100,500,1000,2048 --warmup 5 --iterations 20 --seed 7\n"
                     <<"--cpus CPU_LIST --sibling-cpus CPU_LIST --main-cpu CPU --classify-timing --csv FILE\n"
                     <<"--index-memory default|normal|l3 --l3-device /dev/hisi_soc_cache_mgmt\n"
                     <<"--execution production_async|phased (phased requires one context per group)\n"
                     <<"编译选项：DU_BENCH_INDEX_PREFETCH=0|1 bash test/run_remote_du_bench.sh ...\n"
                     <<"当前二进制 index_prefetch="<<kIndexPrefetch<<'\n';
            return 0;
        }
        const auto value=[&]() { if(++i==argc) throw std::invalid_argument("missing value"); return std::string(argv[i]); };
        if(arg=="--bs") o.batch=std::stoul(value());
        else if(arg=="--workers") o.workers=std::stoul(value());
        else if(arg=="--concurrency") o.concurrency=std::stoul(value());
        else if(arg=="--layers") o.layers=std::stoul(value());
        else if(arg=="--source-capacity") o.capacity=std::stoul(value());
        else if(arg=="--slots") o.slots=std::stoul(value());
        else if(arg=="--union-tokens") o.unionTokens=std::stoul(value());
        else if(arg=="--misses") o.misses=List(value());
        else if(arg=="--warmup") o.warmup=std::stoul(value());
        else if(arg=="--iterations") o.iterations=std::stoul(value());
        else if(arg=="--seed") o.seed=std::stoul(value());
        else if(arg=="--execution") o.execution=value();
        else if(arg=="--cpus") o.cpus=List(value());
        else if(arg=="--sibling-cpus") o.siblings=List(value());
        else if(arg=="--main-cpu") o.mainCpu=std::stoi(value());
        else if(arg=="--classify-timing") o.classify=true;
        else if(arg=="--csv") o.csv=value();
        else if(arg=="--index-memory") o.indexMemory=value();
        else if(arg=="--l3-device") o.l3Device=value();
        else throw std::invalid_argument("unknown option: "+arg);
    }
    Require(o.batch>0 && o.batch<=32 && o.layers>0 && o.layers<=128 && o.iterations>0 &&
        o.concurrency>=1 && o.concurrency<=2 && o.workers>0 && o.workers<=16*o.concurrency &&
        o.capacity>=8192 && o.capacity<=262144 && o.capacity%128==0 && o.slots%128==0 &&
        o.unionTokens>=2048 && o.unionTokens<=4096 && o.slots>=o.unionTokens && o.slots<=o.capacity &&
        !o.misses.empty(),"invalid shape/workers/iterations");
    for(auto m:o.misses) Require(m<=2048 && m<=o.capacity-o.slots,"invalid union miss capacity");
    Require(o.execution=="phased" || o.execution=="production_async","invalid execution");
    Require(o.execution!="phased" || o.concurrency>=(o.batch+15)/16,
        "phased needs one context per group; BS>16 requires concurrency=2");
    Require(o.indexMemory=="default" || o.indexMemory=="normal" || o.indexMemory=="l3","invalid index-memory");
    Require(o.indexMemory!="l3" || o.mainCpu>=0,"L3 probe requires explicit --main-cpu and --cpus");
    Require(o.mainCpu<0 || !o.cpus.empty(),"--main-cpu requires explicit --cpus");
    if(o.mainCpu>=0) {
        auto primary=o.cpus; primary.push_back(uint32_t(o.mainCpu)); CheckCpuList(primary);
    }
    // 显式主核时已要求所有worker显式绑核，且各case的NUMA first-touch保持一致。
    BindAndReport("bench",0,o.mainCpu);
    std::ofstream csv(o.csv); Require(bool(csv),"cannot open CSV"); csv<<std::setprecision(10);
    csv<<"bs,workers,helper_threads,concurrency,layers,source_capacity,slots,union_tokens,misses,step,layer,group,requests,payload_bytes,prepare_us,gather_us,commit_us,group_ready_us,group_total_us,batch_ready_us,batch_total_us,classify_mean_us,classify_max_us,index_memory,index_prefetch,execution,batch_prepare_us,batch_gather_us,batch_commit_us,seed\n";
    std::ofstream summary(o.csv+".summary.csv"); Require(bool(summary),"cannot open summary CSV");
    summary<<std::setprecision(10)<<"bs,workers,helper_threads,concurrency,layers,source_capacity,slots,union_tokens,misses,verified";
    const std::array<const char*,7> names{"group_prepare","group_gather","group_commit","batch_ready","batch_cpu",
                                        "group_classify_mean","group_classify_max"};
    for(auto name:names) summary<<','<<name<<"_mean_us,"<<name<<"_p50_us,"<<name<<"_p95_us";
    summary<<",index_memory,index_prefetch\n";
    std::vector<std::string> summaries;
    for(auto m:o.misses) {
        const auto samples=Run(o,m);
        std::vector<double> prepare,gather,commit,batch,batchReady,classifyMean,classifyMax;
        for(const auto& s:samples) {
            csv<<o.batch<<','<<o.workers<<','<<o.workers<<','<<o.concurrency<<','<<o.layers<<','<<o.capacity<<','
               <<o.slots<<','<<o.unionTokens<<','<<m<<','<<s.step<<','<<s.layer<<','<<s.group<<','<<s.requests<<','
               <<uint64_t(s.requests)*m*kTokenBytes<<','<<s.prepare<<','<<s.gather<<','<<s.commit<<','<<s.groupReady<<','
               <<s.groupTotal<<','<<s.batchReady<<','<<s.batchTotal<<',';
            if(o.classify) csv<<s.classifyMean;
            csv<<','; if(o.classify) csv<<s.classifyMax; csv<<','<<o.indexMemory<<','<<kIndexPrefetch<<','<<o.execution<<',';
            if(o.execution=="phased") csv<<s.batchPrepare<<','<<s.batchGather<<','<<s.batchCommit;
            else csv<<",,";
            csv<<','<<o.seed<<'\n';
            prepare.push_back(s.prepare); gather.push_back(s.gather); commit.push_back(s.commit);
            if(o.classify) { classifyMean.push_back(s.classifyMean); classifyMax.push_back(s.classifyMax); }
            if(!s.group) { batch.push_back(s.batchTotal); batchReady.push_back(s.batchReady); }
        }
        std::ostringstream line; line<<std::fixed<<std::setprecision(3)
            <<"POOL_CPU_RESULT bs="<<o.batch<<" workers="<<o.workers<<" helpers="<<o.workers
            <<" concurrency="<<o.concurrency<<" misses="<<m<<" verified=1 index_memory="<<o.indexMemory
            <<" index_prefetch="<<kIndexPrefetch;
        summary<<o.batch<<','<<o.workers<<','<<o.workers<<','<<o.concurrency<<','<<o.layers<<','<<o.capacity<<','
               <<o.slots<<','<<o.unionTokens<<','<<m<<",1";
        const auto metric=[&](const char* name,const std::vector<double>& values) {
            if(values.empty()) { summary<<",,,"; return; }
            summary<<','<<std::accumulate(values.begin(),values.end(),0.)/values.size()
                   <<','<<Quantile(values,.5)<<','<<Quantile(values,.95);
            line<<' '<<name<<"_mean_us="<<std::accumulate(values.begin(),values.end(),0.)/values.size()
                <<' '<<name<<"_p50_us="<<Quantile(values,.5)<<' '<<name<<"_p95_us="<<Quantile(values,.95);
        };
        metric("group_prepare",prepare); metric("group_gather",gather); metric("group_commit",commit);
        metric("batch_ready",batchReady); metric("batch_cpu",batch);
        metric("group_classify_mean",classifyMean); metric("group_classify_max",classifyMax);
        summary<<','<<o.indexMemory<<','<<kIndexPrefetch<<'\n';
        summaries.push_back(line.str()); std::cout<<summaries.back()<<std::endl;
    }
    csv.flush(); Require(bool(csv),"CSV write failed");
    summary.flush(); Require(bool(summary),"summary CSV write failed");
    std::cout<<"POOL_CPU_PERFORMANCE_SUMMARY\n";
    for(const auto& line:summaries) std::cout<<line<<'\n';
    std::cout<<"POOL_CPU_BENCH_OK csv="<<o.csv<<std::endl;
    return 0;
} catch(const std::exception& e) { std::cerr<<"POOL_CPU_BENCH_ERROR "<<e.what()<<std::endl; return 1; }
