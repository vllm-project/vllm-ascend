// SPDX-License-Identifier: Apache-2.0
// 正式 CPU Gather 基准扩展：真实 Store/PUT/PageSource + 生产 SharedGather。
// 不执行 URMA，不修改生产 DU 状态机；fixture/规划/Gather 的计时边界分别报告。
#pragma once
#include "../host_offload/remote_store_binding.h"
#include "../host_offload/shared_gather.h"
#include "../host_offload/cpu_placement.h"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace interval_gather_bench {
using Clock=std::chrono::steady_clock;
using remote_du::kTokenBytes;
inline double Us(Clock::time_point begin,Clock::time_point end) {
    return std::chrono::duration<double,std::micro>(end-begin).count();
}
inline void Check(bool ok,const std::string& message) {
    if(!ok) throw std::runtime_error(message);
}
inline void Check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
inline std::vector<std::string> Split(const std::string& text) {
    std::stringstream stream(text); std::string item; std::vector<std::string> result;
    while(std::getline(stream,item,',')) { Check(!item.empty(),"empty list item"); result.push_back(item); }
    return result;
}
struct Options {
    uint32_t batch=16,workers=7,layers=4,capacity=131072,slots=12288,misses=300;
    uint32_t warmup=5,iterations=30,seed=7,chunkBytes=512*1024;
    int mainCpu=-1,numa=-1;
    bool prefault=true;
    std::vector<uint32_t> cpus;
    std::vector<double> densities{.18,.24,.30};
    std::vector<std::string> patterns{"uniform","clustered"};
    std::string directory,csv="tmp/remote_du_interval_gather.csv",thp="default";
};
inline Options Parse(int argc,char** argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--help") continue;
        const auto value=[&]() {
            Check(++i<argc,"missing value for "+arg); return std::string(argv[i]);
        };
        if(arg=="--experiment") Check(value()=="interval-gather","invalid experiment");
        else if(arg=="--bs") o.batch=std::stoul(value());
        else if(arg=="--workers") o.workers=std::stoul(value());
        else if(arg=="--concurrency") Check(value()=="1","interval-gather uses one active command");
        else if(arg=="--layers") o.layers=std::stoul(value());
        else if(arg=="--source-capacity") o.capacity=std::stoul(value());
        else if(arg=="--slots") o.slots=std::stoul(value());
        else if(arg=="--misses") {
            const auto count=value(); Check(count.find(',')==std::string::npos,"interval-gather accepts one fixed miss count");
            o.misses=std::stoul(count);
        }
        else if(arg=="--warmup") o.warmup=std::stoul(value());
        else if(arg=="--iterations") o.iterations=std::stoul(value());
        else if(arg=="--seed") o.seed=std::stoul(value());
        else if(arg=="--main-cpu") o.mainCpu=std::stoi(value());
        else if(arg=="--cpus") for(const auto& item:Split(value())) o.cpus.push_back(std::stoul(item));
        else if(arg=="--hit-densities") {
            o.densities.clear(); for(const auto& item:Split(value())) o.densities.push_back(std::stod(item));
        } else if(arg=="--patterns") o.patterns=Split(value());
        else if(arg=="--pipeline-mib") {
            const double bytes=std::stod(value())*1024*1024;
            Check(std::isfinite(bytes) && bytes>=512*1024 && bytes<=64*1024*1024,"pipeline-mib must be 0.5..64");
            o.chunkBytes=uint32_t(bytes);
        } else if(arg=="--backing-dir") o.directory=value();
        else if(arg=="--store-numa-node") o.numa=std::stoi(value());
        else if(arg=="--store-thp") o.thp=value();
        else if(arg=="--prefault") {
            const auto mode=value(); Check(mode=="on" || mode=="off","prefault must be on/off"); o.prefault=mode=="on";
        } else if(arg=="--csv") o.csv=value();
        else throw std::invalid_argument("unsupported interval-gather option: "+arg);
    }
    Check(o.batch && o.batch<=16 && o.workers && o.workers<=32 && o.layers && o.layers<=128 &&
        o.capacity>=8192 && o.capacity<=262144 && !(o.capacity%128) && o.slots>=2048 &&
        o.slots<o.capacity && !(o.slots%128) && o.misses && o.misses<=2048 &&
        o.misses<=o.capacity-o.slots && o.iterations && !o.densities.empty() && !o.patterns.empty(),
        "invalid interval-gather shape (one command supports BS1..16)");
    for(const auto density:o.densities)
        Check(std::isfinite(density) && density>=0 && density<1 &&
            uint32_t(std::llround(density*o.slots))+o.misses<=o.slots,"insufficient cold slots for misses");
    for(const auto& pattern:o.patterns) Check(pattern=="uniform" || pattern=="clustered","patterns: uniform,clustered");
    Check(o.cpus.empty() || o.cpus.size()==o.workers,"need exactly one CPU per Gather worker");
    Check(o.mainCpu<0 || !o.cpus.empty(),"main-cpu requires explicit worker cpus");
    auto cpus=o.cpus; if(o.mainCpu>=0) cpus.push_back(uint32_t(o.mainCpu)); remote_du::CheckCpuList(cpus);
    remote_store::StoreThpMode(o.thp.c_str());
    return o;
}
struct Scratch {
    std::string directory,store,bus;
    explicit Scratch(const std::string& parent) {
        const std::string base=parent.empty() ? (std::getenv("TMPDIR") ? std::getenv("TMPDIR"):"/tmp"):parent;
        std::string pattern=base+"/interval-gather-XXXXXX";
        std::vector<char> name(pattern.begin(),pattern.end()); name.push_back(0);
        Check(mkdtemp(name.data())!=nullptr,"cannot create benchmark backing directory: "+base);
        char resolved[4096]; Check(realpath(name.data(),resolved)!=nullptr,"cannot resolve backing directory");
        directory=resolved; store=directory+"/kv"; bus=directory+"/gather";
    }
    ~Scratch() { if(!bus.empty()) unlink(bus.c_str()); if(!store.empty()) unlink(store.c_str());
        if(!directory.empty()) rmdir(directory.c_str()); }
};
inline uint8_t Value(uint32_t layer,uint32_t row,uint32_t token,uint32_t byte) {
    // 前12B包含完整身份，避免纯周期字节模式漏掉token相差251等错路由。
    if(byte<4) return uint8_t(layer>>(byte*8));
    if(byte<8) return uint8_t(row>>((byte-4)*8));
    if(byte<12) return uint8_t(token>>((byte-8)*8));
    return uint8_t((uint64_t(layer)*71+uint64_t(row)*43+uint64_t(token)*11+byte*3+23)%251);
}
struct StoreSource {
    std::shared_ptr<remote_store::Store> store;
    std::shared_ptr<remote_du::PageSource> pages;
    StoreSource(const Options& o,const Scratch& scratch) {
        const uint64_t bytes=uint64_t(o.layers)*o.batch*o.capacity*kTokenBytes;
        std::cout<<"INTERVAL_STORE_BEGIN source_bytes="<<bytes<<" backing="<<scratch.store
            <<" initialization_outside_roi=1"<<std::endl;
        store=std::make_shared<remote_store::Store>(scratch.store,
            remote_store::Layout{o.layers,o.batch,o.capacity},bytes,o.numa);
        std::vector<uint64_t> handles(o.batch),versions;
        for(uint32_t row=0;row<o.batch;++row) handles[row]=store->Create(0x494e5447,row,o.capacity);
        // 每批128-token页按row交错PUT，避免用一块理想连续vector替代Store页布局。
        std::vector<uint8_t> data(uint64_t(o.batch)*remote_store::kPageBytes);
        std::vector<uint32_t> logical(o.batch);
        for(uint32_t layer=0;layer<o.layers;++layer) {
            for(uint32_t page=0;page<o.capacity/128;++page) {
                std::fill(logical.begin(),logical.end(),page);
                for(uint32_t row=0;row<o.batch;++row) for(uint32_t t=0;t<128;++t)
                    for(uint32_t byte=0;byte<kTokenBytes;++byte)
                        data[(uint64_t(row)*128+t)*kTokenBytes+byte]=Value(layer,row,page*128+t,byte);
                store->Put(layer,handles,logical,data.data(),data.size());
            }
            std::cout<<"INTERVAL_STORE_PUT_DONE layer="<<layer<<" layers="<<o.layers<<std::endl;
        }
        for(const auto& done:store->Wait(handles,std::vector<uint32_t>(o.batch,o.capacity/128),1000))
            versions.push_back(done.version);
        pages=remote_store::BindPages("",store->id(),o.layers,o.capacity,handles,versions,{},store);
        std::cout<<"INTERVAL_STORE_READY source_bytes="<<bytes<<" layout=page_interleaved_rows token_bytes=656"
            <<" numa_node="<<o.numa<<" thp="<<o.thp<<" prefault="<<o.prefault<<std::endl;
    }
    uint64_t Offset(const Options& o,uint32_t layer,uint32_t row,uint32_t token) const {
        return pages->offsets[(uint64_t(layer)*o.batch+row)*(o.capacity/128)+token/128]+uint64_t(token%128)*kTokenBytes;
    }
};
struct RowFixture {
    uint32_t hand=0;
    std::vector<uint8_t> protectedSlots;
    std::vector<uint32_t> misses;
};
struct Fixture { uint32_t layer=0; std::vector<RowFixture> rows; };
struct Owners {
    std::vector<std::vector<uint32_t>> rows,nonresident;
    explicit Owners(const Options& o) {
        std::mt19937 rng(o.seed); rows.resize(o.batch); nonresident.resize(o.batch);
        std::vector<uint32_t> tokens(o.capacity); std::iota(tokens.begin(),tokens.end(),0);
        for(uint32_t row=0;row<o.batch;++row) {
            std::shuffle(tokens.begin(),tokens.end(),rng);
            rows[row]={tokens.begin(),tokens.begin()+o.slots};
            nonresident[row]={tokens.begin()+o.slots,tokens.end()};
        }
    }
};
inline std::vector<Fixture> Fixtures(const Options& o,const Owners& owners,double density,const std::string& pattern) {
    std::mt19937 rng(o.seed+uint32_t(std::llround(density*10000)));
    const uint32_t protectedCount=uint32_t(std::llround(density*o.slots));
    std::vector<Fixture> result((o.warmup+o.iterations)*o.layers);
    std::vector<uint32_t> slots(o.slots); std::iota(slots.begin(),slots.end(),0);
    for(uint32_t f=0;f<result.size();++f) {
        auto& fixture=result[f]; fixture.layer=f%o.layers; fixture.rows.resize(o.batch);
        for(uint32_t row=0;row<o.batch;++row) {
            auto& r=fixture.rows[row]; r.hand=rng()%o.slots; r.protectedSlots.resize(o.slots);
            if(pattern=="uniform") {
                std::shuffle(slots.begin(),slots.end(),rng);
                for(uint32_t n=0;n<protectedCount;++n) r.protectedSlots[slots[n]]=1;
            } else {
                // 明确的双簇压力布局：两个候选起点前方各放一簇；不是实际模型分布声明。
                for(uint32_t n=0;n<protectedCount;++n)
                    r.protectedSlots[(r.hand+(n%2)*(o.slots/2)+n/2)%o.slots]=1;
            }
            // fixture不计时，但也不必为300个miss每次复制/洗牌整个C-H候选域。
            std::unordered_set<uint32_t> selected; selected.reserve(o.misses*2);
            const auto& nonresident=owners.nonresident[row];
            while(selected.size()<o.misses) selected.insert(nonresident[rng()%nonresident.size()]);
            r.misses.assign(selected.begin(),selected.end());
            std::sort(r.misses.begin(),r.misses.end());
        }
    }
    return result;
}
struct Entry { uint32_t row=0,token=0,slot=0; bool reload=false; };
struct Candidate { uint32_t start=0,length=0,runs=0; };
inline Candidate Scan(const Options& o,const RowFixture& r,uint32_t start) {
    Candidate candidate{start,0,0}; uint32_t cold=0;
    while(cold<o.misses && candidate.length<o.slots) {
        const uint32_t slot=(start+candidate.length)%o.slots;
        cold+=!r.protectedSlots[slot]; ++candidate.length;
    }
    Check(cold==o.misses,"interval has insufficient cold slots");
    candidate.runs=start+candidate.length>o.slots ? 2:1;
    return candidate;
}
struct Plan {
    std::vector<Entry> misses,interval;
    uint32_t firstLength=0,chosenSecond=0;
};
inline void BuildPlan(const Options& o,const Owners& owners,const Fixture& fixture,Plan& p) {
    p.misses.clear(); p.interval.clear(); p.firstLength=0; p.chosenSecond=0;
    for(uint32_t row=0;row<o.batch;++row) {
        const auto& r=fixture.rows[row]; const auto a=Scan(o,r,r.hand);
        const auto b=Scan(o,r,(r.hand+o.slots/2)%o.slots);
        const bool second=b.length<a.length || (b.length==a.length && b.runs<a.runs);
        const auto chosen=second ? b:a; p.firstLength+=a.length; p.chosenSecond+=second;
        uint32_t miss=0;
        for(uint32_t n=0;n<chosen.length;++n) {
            const uint32_t slot=(chosen.start+n)%o.slots;
            const bool reload=r.protectedSlots[slot]!=0;
            Entry e{row,reload ? owners.rows[row][slot]:r.misses[miss++],slot,reload};
            p.interval.push_back(e); if(!reload) p.misses.push_back(e);
        }
        Check(miss==o.misses,"planned miss count mismatch");
    }
}
inline uint32_t Runs(const std::vector<Entry>& entries) {
    uint32_t runs=0;
    for(size_t i=0;i<entries.size();++i)
        runs+=!i || entries[i].row!=entries[i-1].row || entries[i].slot!=entries[i-1].slot+1;
    return runs;
}
struct Input {
    std::vector<Entry> entries;
    std::vector<uint64_t> sources;
    std::vector<uint32_t> offsets,rows;
    double prepareUs=0;
    uint32_t sourcePages=0,sourceRuns=0;
};
inline void Prepare(const Options& o,const StoreSource& source,uint32_t layer,const std::vector<Entry>& entries,
    bool sorted,Input& input) {
    const auto begin=Clock::now(); input.entries=entries;
    if(sorted) std::sort(input.entries.begin(),input.entries.end(),[&](const Entry& a,const Entry& b) {
        if(a.row!=b.row) return a.row<b.row;
        return source.Offset(o,layer,a.row,a.token)<source.Offset(o,layer,b.row,b.token);
    });
    input.sources.resize(input.entries.size()); input.offsets.assign(o.batch+1,0); input.rows.resize(o.batch);
    std::iota(input.rows.begin(),input.rows.end(),0);
    for(size_t i=0;i<input.entries.size();++i) {
        const auto& e=input.entries[i]; input.sources[i]=source.Offset(o,layer,e.row,e.token); ++input.offsets[e.row+1];
    }
    std::partial_sum(input.offsets.begin(),input.offsets.end(),input.offsets.begin());
    input.prepareUs=Us(begin,Clock::now());
    // 下列计数只用于解释结果，严格排除在offset准备/Gather计时之外。
    auto pages=input.sources;
    for(auto& page:pages) page/=remote_store::kPageBytes;
    std::sort(pages.begin(),pages.end()); input.sourcePages=uint32_t(std::unique(pages.begin(),pages.end())-pages.begin());
    input.sourceRuns=0;
    for(size_t i=0;i<input.sources.size();++i) input.sourceRuns+=!i || input.sources[i]!=input.sources[i-1]+kTokenBytes;
}
class Workers {
public:
    Workers(const Options& o,remote_du::SharedGather& gather):gather_(gather) {
        try {
            for(uint32_t w=0;w<o.workers;++w) threads_.emplace_back([&,w] {
                try { remote_du::BindAndReport("interval_gather",w,o.cpus.empty() ? -1:int(o.cpus[w])); }
                catch(...) { failed_.store(true); }
                initialized_.fetch_add(1,std::memory_order_release); uint32_t cursor=w;
                while(!stop_.load(std::memory_order_acquire)) gather_.Work(w,cursor,nullptr);
            });
            while(initialized_.load(std::memory_order_acquire)!=o.workers) std::this_thread::yield();
            Check(!failed_.load(),"Gather worker affinity initialization failed");
        } catch(...) { Stop(); throw; }
    }
    ~Workers() { Stop(); }
private:
    void Stop() { stop_.store(true,std::memory_order_release); for(auto& t:threads_) if(t.joinable()) t.join(); }
    remote_du::SharedGather& gather_;
    std::vector<std::thread> threads_;
    std::atomic<bool> stop_{false},failed_{false};
    std::atomic<uint32_t> initialized_{0};
};
struct Sample {
    uint32_t frame=0,layer=0,mode=0,position=0,count=0,reload=0,runs=0,sourcePages=0,sourceRuns=0,firstLength=0,second=0,lastWorker=0;
    double plan=0,prepare=0,submit=0,gather=0,window=0,maxTask=0,actualGBps=0,usefulGBps=0;
};
inline Sample Gather(const Options& o,remote_du::SharedGather& gather,const Input& input,uint64_t generation) {
    Sample sample; sample.count=uint32_t(input.entries.size()); sample.prepare=input.prepareUs;
    sample.runs=Runs(input.entries); sample.sourcePages=input.sourcePages; sample.sourceRuns=input.sourceRuns;
    remote_du::Request request{}; request.batch=o.batch; request.generation=generation;
    const auto prepare=Clock::now();
    gather.Begin(0,request,true,sample.count,o.chunkBytes/kTokenBytes,input.offsets.data(),input.rows.data(),true);
    std::copy(input.sources.begin(),input.sources.end(),gather.sources(0));
    sample.submit=Us(prepare,Clock::now());
    remote_du::GatherTiming timing; timing.dispatch=remote_du::IoNow();
    const auto begin=Clock::now(); gather.Publish(0);
    while(!gather.Ready(0,0,sample.count)) {
        if(Us(begin,Clock::now())>30e6) throw std::runtime_error("interval Gather timeout");
    }
    sample.gather=Us(begin,Clock::now()); timing=gather.Timing(0,timing);
    sample.window=(timing.end-timing.begin)/1000.; sample.maxTask=timing.workerMaxNs/1000.;
    sample.lastWorker=timing.lastWorker%100;
    sample.actualGBps=double(sample.count)*kTokenBytes/(sample.gather*1000.);
    sample.usefulGBps=double(o.batch)*o.misses*kTokenBytes/(sample.gather*1000.);
    return sample;
}
inline void Verify(const Options& o,const Fixture& fixture,const Owners& owners,const Plan& plan,
    const Input& input,const uint8_t* payload) {
    std::vector<uint32_t> installed(o.batch);
    for(const auto& e:plan.interval) {
        Check(e.slot<o.slots && e.token<o.capacity,"invalid interval token/slot");
        if(e.reload) Check(fixture.rows[e.row].protectedSlots[e.slot] && owners.rows[e.row][e.slot]==e.token,
            "protected hit changed slot or token");
        else {
            Check(!fixture.rows[e.row].protectedSlots[e.slot] &&
                std::binary_search(fixture.rows[e.row].misses.begin(),fixture.rows[e.row].misses.end(),e.token),
                "miss overwrote a protected slot or missing token"); ++installed[e.row];
        }
    }
    for(auto count:installed) Check(count==o.misses,"missing true miss installation");
    std::vector<int32_t> expected(size_t(o.batch)*o.slots,-1);
    std::vector<uint8_t> visited(expected.size());
    std::vector<std::vector<uint32_t>> emittedMisses(o.batch);
    for(const auto& e:plan.interval) expected[size_t(e.row)*o.slots+e.slot]=int32_t(e.token);
    std::fill(installed.begin(),installed.end(),0);
    for(size_t i=0;i<input.entries.size();++i) {
        const auto& e=input.entries[i];
        Check(e.row<o.batch && e.slot<o.slots,"invalid reordered destination");
        const auto target=size_t(e.row)*o.slots+e.slot;
        Check(!visited[target] && expected[target]==int32_t(e.token),"source ordering changed destination slot mapping");
        visited[target]=1; installed[e.row]+=!e.reload;
        if(!e.reload) emittedMisses[e.row].push_back(e.token);
        for(uint32_t byte=0;byte<kTokenBytes;++byte)
            Check(payload[i*kTokenBytes+byte]==Value(fixture.layer,e.row,e.token,byte),"656B Gather payload mismatch");
    }
    for(auto count:installed) Check(count==o.misses,"reordered payload lost a true miss");
    for(uint32_t row=0;row<o.batch;++row) {
        std::sort(emittedMisses[row].begin(),emittedMisses[row].end());
        Check(emittedMisses[row]==fixture.rows[row].misses,"reordered payload changed true miss set");
    }
}
inline double Quantile(std::vector<double> values,double q) {
    std::sort(values.begin(),values.end()); const double index=q*(values.size()-1);
    const auto lo=size_t(index),hi=size_t(std::ceil(index)); return values[lo]+(values[hi]-values[lo])*(index-lo);
}
inline const char* Mode(uint32_t mode) {
    return mode==0 ? "miss-only":mode==1 ? "interval-dst":"same-token-source-order";
}
inline int Run(int argc,char** argv) {
    for(int i=1;i<argc;++i) if(std::string(argv[i])=="--help") {
        std::cout<<"--experiment interval-gather --bs 16 --workers 7 --concurrency 1 --layers 4\n"
            <<"--source-capacity 131072 --slots 12288 --misses 300 --hit-densities 0.18,0.24,0.30\n"
            <<"--patterns uniform,clustered --pipeline-mib 0.5 --warmup 5 --iterations 30 --seed 7\n"
            <<"--cpus CPU_LIST --main-cpu CPU --backing-dir DIR --store-numa-node -1\n"
            <<"--store-thp default|madvise|never --prefault on|off --csv FILE\n"
            <<"密度=H内受保护slot比例；clustered=两个候选前方双簇。三路同输入，真实Store/生产Gather，无URMA。\n";
        return 0;
    }
    const auto o=Parse(argc,argv);
    std::cout<<"REPRODUCE_COMMAND:"; for(int i=0;i<argc;++i) std::cout<<' '<<std::quoted(argv[i]); std::cout<<std::endl;
    Check(!setenv("REMOTE_OFFLOAD_STORE_THP",o.thp.c_str(),1) &&
        !setenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT",o.prefault ? "read":"off",1),"cannot configure Store environment");
    remote_du::BindAndReport("interval_poll",0,o.mainCpu);
    Scratch scratch(o.directory); StoreSource source(o,scratch);
    auto sharedReplyOwner=remote_du::SharedGather::Create(
        scratch.bus,{{scratch.store,source.store->backingBytes(),19100,o.prefault}});
    remote_du::SharedGather gather(scratch.bus,1,0); gather.Attach(scratch.store,source.store->backingBytes());
    std::memset(gather.reply(),0,gather.replyBytes());
    if(o.prefault) gather.Regions([](const char* name,const void* base,size_t bytes) {
        if(std::string(name)!="kv_store") return;
        const auto* data=static_cast<const volatile uint8_t*>(base); uint8_t sink=0;
        const auto page=size_t(sysconf(_SC_PAGESIZE)); for(size_t at=0;at<bytes;at+=page) sink^=data[at];
        (void)sink;
    });
    Owners owners(o);
    std::ofstream csv(o.csv),summary(o.csv+".summary.csv"),report(o.csv+".summary.txt");
    Check(bool(csv) && bool(summary) && bool(report),"cannot open interval Gather output");
    csv<<std::setprecision(10)<<"density,pattern,step,layer,mode,order_position,bs,H,M,L,reload,gather_tokens,actual_interval_density,wr_runs,first_candidate_L,second_choices,source_pages,source_runs,plan_us,source_prepare_us,submit_us,gather_us,gather_window_us,max_task_us,last_worker,payload_bytes,actual_GBps,useful_GBps\n";
    summary<<std::setprecision(10)<<"density,pattern,mode,samples,metric,mean,p50,p95,p99,max\n";
    report<<"CPU interval Gather：真实Store PUT/mmap/PageSource与生产SharedGather；不含URMA、NPU或端到端TPOT。\n"
        <<"H="<<o.slots<<" M/request="<<o.misses<<" B="<<o.batch<<" C="<<o.capacity<<" layers="<<o.layers
        <<" workers="<<o.workers<<" pipeline_bytes="<<o.chunkBytes<<"\n"
        <<"密度是H内protected slot比例；actual_interval_density是选中区间reload/L，不是DRAM/LLC命中率。\n"
        <<"clustered为两个候选起点前方双簇；目的连续extent假设下wr_runs仅为理想WR数，不执行WR。\n"
        <<"plan含两个候选扫描与输出；source_prepare含source-order排序与页表寻址；submit含生产Begin/offset复制；Gather从Publish到Ready。\n"
        <<"fixture为满resident的独立快照；不执行ClassifyUnion、完整TopK→slot映射或Commit，不能把plan_us解释为完整DU成本。\n"
        <<"max_task_us是生产128-token任务最大时长，不是worker整轮累计。三variant用平衡随机顺序，warmup按完整layer轮次。\n"
        <<"L/reload均为新区间计划每请求数量；gather_tokens是该variant实际整批复制条数，miss-only只复制M。\n"
        <<"同fixture的后两路会重用CPU缓存；first_exposure指标只取order_position=0，也不能声称全部来自DRAM。配对差值用于描述，不独立证明冷DRAM收益。\n";
    uint64_t generation=0;
    Workers workers(o,gather);
    for(const auto density:o.densities) for(const auto& pattern:o.patterns) {
        std::cout<<"INTERVAL_GATHER_CASE_BEGIN density="<<density<<" pattern="<<pattern<<" fixture_outside_roi=1"<<std::endl;
        const auto fixtures=Fixtures(o,owners,density,pattern);
        std::vector<Sample> samples; samples.reserve(size_t(o.iterations)*o.layers*3);
        Plan plan; plan.misses.reserve(o.batch*o.misses); plan.interval.reserve(o.batch*o.slots);
        std::array<Input,3> inputs;
        for(auto& input:inputs) { input.entries.reserve(o.batch*o.slots); input.sources.reserve(o.batch*o.slots); }
        std::mt19937 order(o.seed+911);
        std::array<uint32_t,3> baseOrder{0,1,2};
        for(uint32_t f=0;f<fixtures.size();++f) {
            const auto& fixture=fixtures[f]; const auto begin=Clock::now(); BuildPlan(o,owners,fixture,plan);
            const double planUs=Us(begin,Clock::now());
            Check(plan.interval.size()<=remote_du::kMaxMisses,"interval exceeds production SharedGather command capacity");
            Prepare(o,source,fixture.layer,plan.misses,false,inputs[0]);
            Prepare(o,source,fixture.layer,plan.interval,false,inputs[1]);
            Prepare(o,source,fixture.layer,plan.interval,true,inputs[2]);
            if(f%3==0) std::shuffle(baseOrder.begin(),baseOrder.end(),order);
            for(uint32_t position=0;position<3;++position) {
                const auto mode=baseOrder[(position+f%3)%3];
                auto s=Gather(o,gather,inputs[mode],++generation); s.frame=f; s.layer=fixture.layer; s.mode=mode;
                s.position=position; s.plan=planUs; s.reload=uint32_t(plan.interval.size())-o.batch*o.misses;
                s.firstLength=plan.firstLength; s.second=plan.chosenSecond;
                if(f/o.layers>=o.warmup) samples.push_back(s);
            }
        }
        // 所有计时结束后，再执行最后一轮各layer/variant验证，避免验证预热下一路测量。
        for(uint32_t f=uint32_t(fixtures.size())-o.layers;f<fixtures.size();++f) {
            const auto& fixture=fixtures[f]; BuildPlan(o,owners,fixture,plan);
            Prepare(o,source,fixture.layer,plan.misses,false,inputs[0]);
            Prepare(o,source,fixture.layer,plan.interval,false,inputs[1]);
            Prepare(o,source,fixture.layer,plan.interval,true,inputs[2]);
            for(uint32_t mode=0;mode<3;++mode) {
                Gather(o,gather,inputs[mode],++generation);
                Verify(o,fixture,owners,plan,inputs[mode],gather.reply()+remote_du::kPayloadOffset);
            }
        }
        for(const auto& s:samples) {
            const double actual=double(s.reload)/(o.batch*o.misses+s.reload);
            csv<<density<<','<<pattern<<','<<s.frame/o.layers-o.warmup<<','<<s.layer<<','<<Mode(s.mode)<<','<<s.position<<','<<o.batch
                <<','<<o.slots<<','<<o.misses<<','<<o.misses+double(s.reload)/o.batch<<','<<double(s.reload)/o.batch<<','<<s.count<<','<<actual
                <<','<<s.runs<<','<<s.firstLength<<','<<s.second<<','<<s.sourcePages<<','<<s.sourceRuns<<','<<s.plan
                <<','<<s.prepare<<','<<s.submit<<','<<s.gather<<','<<s.window<<','<<s.maxTask<<','<<s.lastWorker
                <<','<<uint64_t(s.count)*kTokenBytes<<','<<s.actualGBps<<','<<s.usefulGBps<<'\n';
        }
        const auto metric=[&](const std::string& mode,const std::string& name,const std::vector<double>& values) {
            const double mean=std::accumulate(values.begin(),values.end(),0.)/values.size();
            summary<<density<<','<<pattern<<','<<mode<<','<<values.size()<<','<<name<<','<<mean<<','
                <<Quantile(values,.5)<<','<<Quantile(values,.95)<<','<<Quantile(values,.99)<<','<<*std::max_element(values.begin(),values.end())<<'\n';
            report<<std::fixed<<std::setprecision(3)<<"density="<<density<<" pattern="<<pattern<<" mode="<<mode
                <<" metric="<<name<<" n="<<values.size()<<" mean="<<mean<<" p50="<<Quantile(values,.5)
                <<" p95="<<Quantile(values,.95)<<" p99="<<Quantile(values,.99)<<" max="<<*std::max_element(values.begin(),values.end())<<'\n';
        };
        for(uint32_t mode=0;mode<3;++mode) {
            std::vector<double> elapsed,window,prepare,submit,planTime,actual,useful,counts,reloads,runs,maxTask,
                intervalDensity,firstLength,secondChoices,firstTime,firstActual,firstUseful;
            for(const auto& s:samples) if(s.mode==mode) {
                elapsed.push_back(s.gather); window.push_back(s.window); prepare.push_back(s.prepare); submit.push_back(s.submit);
                planTime.push_back(s.plan); actual.push_back(s.actualGBps); useful.push_back(s.usefulGBps);
                counts.push_back(o.misses+double(s.reload)/o.batch); reloads.push_back(double(s.reload)/o.batch);
                runs.push_back(s.runs); maxTask.push_back(s.maxTask);
                intervalDensity.push_back(double(s.reload)/(o.batch*o.misses+s.reload));
                firstLength.push_back(double(s.firstLength)/o.batch); secondChoices.push_back(s.second);
                if(!s.position) { firstTime.push_back(s.gather); firstActual.push_back(s.actualGBps); firstUseful.push_back(s.usefulGBps); }
            }
            metric(Mode(mode),"gather_us",elapsed); metric(Mode(mode),"gather_window_us",window);
            metric(Mode(mode),"plan_us",planTime); metric(Mode(mode),"source_prepare_us",prepare); metric(Mode(mode),"submit_us",submit);
            metric(Mode(mode),"actual_GBps",actual); metric(Mode(mode),"useful_GBps",useful);
            metric(Mode(mode),"L_per_request",counts); metric(Mode(mode),"reload_per_request",reloads);
            metric(Mode(mode),"wr_runs",runs); metric(Mode(mode),"max_task_us",maxTask);
            metric(Mode(mode),"actual_interval_density",intervalDensity);
            metric(Mode(mode),"first_candidate_L_per_request",firstLength); metric(Mode(mode),"second_choices",secondChoices);
            if(!firstTime.empty()) {
                metric(Mode(mode),"first_exposure_gather_us",firstTime);
                metric(Mode(mode),"first_exposure_actual_GBps",firstActual);
                metric(Mode(mode),"first_exposure_useful_GBps",firstUseful);
            }
            std::cout<<"INTERVAL_GATHER_RESULT density="<<density<<" pattern="<<pattern<<" mode="<<Mode(mode)
                <<" n="<<elapsed.size()<<" gather_p50_us="<<Quantile(elapsed,.5)<<" gather_p95_us="<<Quantile(elapsed,.95)
                <<" actual_GBps_p50="<<Quantile(actual,.5)<<" useful_GBps_p50="<<Quantile(useful,.5)<<" verified=1\n";
        }
        std::vector<std::array<double,3>> paired(size_t(o.iterations)*o.layers);
        for(const auto& s:samples) paired[s.frame-o.warmup*o.layers][s.mode]=s.gather;
        std::vector<double> extra,ordering,bytesOnly;
        for(const auto& times:paired) {
            extra.push_back(times[1]-times[0]); ordering.push_back(times[1]-times[2]); bytesOnly.push_back(times[2]-times[0]);
        }
        metric("paired","interval_minus_miss_us",extra); metric("paired","dst_minus_source_order_us",ordering);
        metric("paired","source_order_minus_miss_us",bytesOnly);
        csv.flush(); summary.flush(); report.flush();
        std::cout<<"INTERVAL_GATHER_CASE_DONE density="<<density<<" pattern="<<pattern<<std::endl;
    }
    Check(bool(csv) && bool(summary) && bool(report),"interval Gather output write failed");
    std::cout<<"INTERVAL_GATHER_OK csv="<<o.csv<<" summary="<<o.csv<<".summary.txt real_store=1 production_gather=1 urma=0\n";
    return 0;
}
} // namespace interval_gather_bench
