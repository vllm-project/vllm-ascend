// SPDX-License-Identifier: Apache-2.0
// 清理前 Pool 的历史 A/B 重放；不代表当前无打点生产路径。
// 当前生产正确性测试见 test_remote_du_clean.cpp。
#include "../host_offload/du_capture.h"
#include "remote_du_reference/remote_du_session.h"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
using namespace remote_du;
static double Percentile(std::vector<double> values,double p) {
    std::sort(values.begin(),values.end());
    return values[std::min(values.size()-1,size_t(p*(values.size()-1)))];
}
int main(int argc,char** argv) try {
    std::string path,csv="remote_du_replay.csv";
    std::string algorithm="baseline",prefetch="none";
    uint32_t requests=32,layers=4,warmup=1,trials=3;
    int mainCpu=-1; std::vector<uint32_t> cpus;
    ExecutionOptions options; options.allocateKv=false;
    std::cout<<"REPRODUCE_COMMAND:";
    for (int i=0;i<argc;++i) { std::cout<<" '"; for (char ch:std::string(argv[i])) std::cout<<(ch=='\'' ? "'\\''" : std::string(1,ch)); std::cout<<"'"; }
    std::cout<<std::endl;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        const auto value=[&]() { if (++i==argc) throw std::invalid_argument("missing option value"); return std::string(argv[i]); };
        if (arg=="--capture") path=value();
        else if (arg=="--csv") csv=value();
        else if (arg=="--workers") options.workers=std::stoul(value());
        else if (arg=="--concurrency") options.concurrency=std::stoul(value());
        else if (arg=="--requests") requests=std::stoul(value());
        else if (arg=="--layers") layers=std::stoul(value());
        else if (arg=="--warmup-steps") warmup=std::stoul(value());
        else if (arg=="--trials") trials=std::stoul(value());
        else if (arg=="--main-cpu") mainCpu=std::stoi(value());
        else if (arg=="--cpus") { std::stringstream list(value()); std::string s; while (std::getline(list,s,',')) cpus.push_back(std::stoul(s)); }
        else if (arg=="--copy-topk") options.copyTopk=true;
        else if (arg=="--worker-first-touch") options.workerFirstTouch=true;
        else if (arg=="--optimized") options.optimized=true;
        else if (arg=="--commit-detail") options.commitDetail=true;
        else if (arg=="--classify-detail") options.classifyDetail=true;
        else if (arg=="--classify-algorithm") {
            algorithm=value();
            if (algorithm=="baseline") options.classify.algorithm=sorted_du::Classifier::Baseline;
            else if (algorithm=="unrolled") options.classify.algorithm=sorted_du::Classifier::Unrolled;
            else if (algorithm=="pairwise") options.classify.algorithm=sorted_du::Classifier::Pairwise;
            else if (algorithm=="pairwise_unchecked") options.classify.algorithm=sorted_du::Classifier::PairwiseUnchecked;
            else if (algorithm=="pairwise_merge_sentinel") options.classify.algorithm=sorted_du::Classifier::PairwiseMergeSentinel;
            else if (algorithm=="pairwise_sentinel") options.classify.algorithm=sorted_du::Classifier::PairwiseSentinel;
            else if (algorithm=="pairwise_local") options.classify.algorithm=sorted_du::Classifier::PairwiseLocal;
            else if (algorithm=="pairwise_heads") options.classify.algorithm=sorted_du::Classifier::PairwiseHeads;
            else if (algorithm=="pairwise_rank") options.classify.algorithm=sorted_du::Classifier::PairwiseRank;
            else if (algorithm=="pairwise_soa") options.classify.algorithm=sorted_du::Classifier::PairwiseSoa;
            else throw std::invalid_argument("classify algorithm: baseline/unrolled/pairwise/pairwise_unchecked/pairwise_merge_sentinel/pairwise_sentinel/pairwise_local/pairwise_heads/pairwise_rank/pairwise_soa");
        }
        else if (arg=="--classify-prefetch") {
            prefetch=value();
            if (prefetch=="none") options.classify.prefetch=sorted_du::Prefetch::None;
            else if (prefetch=="residency") options.classify.prefetch=sorted_du::Prefetch::Residency;
            else if (prefetch=="marks") options.classify.prefetch=sorted_du::Prefetch::Marks;
            else throw std::invalid_argument("classify prefetch: none/residency/marks");
        }
        else if (arg=="--prefetch-distance") options.classify.distance=std::stoul(value());
        else throw std::invalid_argument("unknown option: "+arg);
    }
    if (path.empty() || !requests || !layers || !trials) throw std::invalid_argument("require --capture, positive requests/layers/trials");
    if (!options.classify.distance || options.classify.distance>65536)
        throw std::invalid_argument("prefetch distance must be 1..65536 entries");
    if (options.optimized && (algorithm!="baseline" || prefetch!="none"))
        throw std::invalid_argument("classify A/B must not mix --optimized Commit changes");
    if (mainCpu>=0 && cpus.empty())
        throw std::invalid_argument("--main-cpu requires explicit --cpus; otherwise workers inherit the main CPU mask");
    auto placement=cpus; if (mainCpu>=0) placement.push_back(mainCpu); CheckCpuList(placement);
    BindAndReport("replay",0,mainCpu);
    std::ifstream input(path,std::ios::binary);
    uint64_t magic=0; Init original{}; CaptureRead(input,&magic); CaptureRead(input,&original);
    if (magic!=kCaptureMagic || !Session::ValidInit(original)) throw std::runtime_error("bad capture header");
    if (requests>original.requests || layers>original.layers) throw std::invalid_argument("requested shape exceeds capture");
    std::vector<int32_t> initial(uint64_t(original.layers)*original.requests*original.slots);
    CaptureRead(input,initial.data(),initial.size());
    std::vector<CaptureFrame> raw;
    while (input.peek()!=EOF) raw.push_back(ReadFrame(input));
    std::sort(raw.begin(),raw.end(),[](const auto& a,const auto& b) { return a.request.generation<b.request.generation; });
    std::vector<std::unique_ptr<sorted_du::State>> reference;
    for (size_t i=0;i<initial.size();i+=original.slots)
        reference.emplace_back(new sorted_du::State(original.sourceCapacity,{initial.begin()+i,initial.begin()+i+original.slots}));
    Init init=original; init.requests=init.batch=requests; init.layers=layers;
    if (!options.workers) options.workers=std::min(requests,16U)*options.concurrency;
    std::vector<int32_t> owners;
    for (uint32_t l=0;l<layers;++l) for (uint32_t r=0;r<requests;++r) {
        const size_t at=(uint64_t(l)*original.requests+r)*init.slots;
        owners.insert(owners.end(),initial.begin()+at,initial.begin()+at+init.slots);
    }
    // 先用带检查的基线校验整个 capture，包括被筛掉的请求；unchecked 也不能绕过这里。
    // frames 的 TopK 在 trial 期间只读。校验成本不计入热路径，不能解释为取消校验的端到端收益。
    std::vector<CaptureFrame> frames;
    for (const auto& f:raw) {
        CaptureFrame selected; selected.request=f.request; selected.request.batch=0;
        size_t offset=0;
        for (uint32_t i=0;i<f.request.batch;++i) {
            const uint32_t row=f.descriptors[i].requestHandle-1;
            if (row>=original.requests || f.request.layer>=original.layers) throw std::runtime_error("bad capture row/layer");
            auto& state=*reference[uint64_t(f.request.layer)*original.requests+row];
            if (state.committed()!=f.descriptors[i].appliedGeneration ||
                state.PrepareUpdate(f.topk.data()+i*8192,f.request.generation)!=sorted_du::Status::Ok)
                throw std::runtime_error("capture state/generation mismatch");
            const auto* records=state.misses();
            if (offset+state.missCount()>f.records.size()) throw std::runtime_error("capture miss count mismatch");
            for (uint32_t j=0;j<state.missCount();++j)
                if (records[j].token!=f.records[offset+j].token || records[j].slot!=f.records[offset+j].slot)
                    throw std::runtime_error("capture install record mismatch");
            if (row<requests && f.request.layer<layers) {
                ++selected.request.batch; selected.descriptors.push_back(f.descriptors[i]);
                selected.topk.insert(selected.topk.end(),f.topk.begin()+i*8192,f.topk.begin()+(i+1)*8192);
                selected.records.insert(selected.records.end(),f.records.begin()+offset,f.records.begin()+offset+state.missCount());
            }
            offset+=state.missCount(); state.CommitIndexUpdate(f.request.generation);
        }
        if (offset!=f.records.size()) throw std::runtime_error("capture trailing records");
        if (selected.request.batch) {
            selected.request.payloadBytes=selected.request.batch*8192*4;
            frames.push_back(std::move(selected));
        }
    }
    if (frames.empty()) throw std::runtime_error("empty capture selection");
    const uint32_t groupCount=(requests+15)/16;
    const size_t perStep=layers*groupCount;
    if (frames.size()%perStep || frames.size()<=warmup*perStep) throw std::runtime_error("capture must contain complete measured steps");
    for (size_t i=0;i<frames.size();++i)
        if (frames[i].request.layer!=(i%perStep)/groupCount || frames[i].request.group!=i%groupCount)
            throw std::runtime_error("capture must follow step/layer/group order");
    std::ofstream out(csv);
    if (!out) throw std::runtime_error("cannot open output CSV");
    out<<std::setprecision(12);
    out<<"trial,step,layer,group,request,workers,concurrency,optimized,copy_topk,classify_us,allocate_us,prepare_us,commit_us,copy_us,compact_merge_us,owners_update_us,finalize_us,group_wall_us,step_wall_us,classify_algorithm,classify_prefetch,prefetch_distance,classify_detail,marks_clear_us,merge01_us,merge23_us,merge_pairs_us,resident_match_us,classify_parts_us,classify_residual_us\n";
    std::vector<double> classify,commit,prepare,stepTimes;
    for (uint32_t trial=0;trial<trials;++trial) {
        Session session(init,owners,cpus,options);
        std::unique_ptr<uint8_t[]> replies(new uint8_t[kReplyStride*options.concurrency]);
        struct Result { std::vector<Install> records; std::vector<Session::Sample> samples; double wall=0; };
        std::vector<Result> results(frames.size());
        for (size_t i=0;i<frames.size();++i) {
            results[i].records.resize(frames[i].records.size());
            results[i].samples.resize(frames[i].request.batch);
        }
        std::vector<double> stepDurations(frames.size()/perStep);
        for (size_t step=0;step<frames.size()/perStep;++step) {
            const auto stepStart=Session::Clock::now();
            for (uint32_t l=0;l<layers;++l) {
                std::array<int,2> phase{}; std::array<size_t,2> indices{};
                std::array<Session::Clock::time_point,2> starts{};
                uint32_t next=0,done=0;
                while (done<groupCount) {
                    for (uint32_t id=0;id<options.concurrency;++id) {
                        if (!phase[id] && next<groupCount) {
                            const size_t index=step*perStep+l*groupCount+next;
                            const auto& f=frames[index]; starts[id]=Session::Clock::now();
                            if (session.Start(id,f.request,f.descriptors.data(),f.topk.data(),replies.get()+id*kReplyStride)) {
                                indices[id]=index; phase[id]=1; ++next;
                            }
                        }
                        if (phase[id]==1 && session.PollPrepare(id)) {
                            if (session.response(id).status) throw std::runtime_error("replay Prepare failed");
                            session.StartGather(id,0,session.response(id).missCount); phase[id]=2;
                        }
                        if (phase[id]==2 && session.PollGather(id)) {
                            session.StartCommit(id); phase[id]=3;
                        }
                        if (phase[id]==3 && session.PollCommit(id)) {
                            const double wall=Session::Ns(starts[id])/1000.0;
                            const auto& f=frames[indices[id]];
                            auto& saved=results[indices[id]]; saved.wall=wall;
                            const auto* records=reinterpret_cast<const Install*>(replies.get()+id*kReplyStride+kRecordsOffset);
                            if (session.response(id).missCount!=f.records.size()) throw std::runtime_error("replay miss count differs");
                            std::copy(records,records+f.records.size(),saved.records.begin());
                            for (uint32_t r=0;r<f.request.batch;++r) saved.samples[r]=session.sample(id,r);
                            session.Finish(id); phase[id]=0; ++done;
                        }
                    }
                }
            }
            stepDurations[step]=Session::Ns(stepStart)/1000.0;
        }
        for (uint32_t l=0;l<layers;++l) for (uint32_t r=0;r<requests;++r)
            if (session.owners(l,r)!=reference[uint64_t(l)*original.requests+r]->owners())
                throw std::runtime_error("replay final owners mismatch");
        for (size_t i=0;i<frames.size();++i) {
            const auto& saved=results[i]; const auto& f=frames[i]; const size_t step=i/perStep;
            if (std::memcmp(saved.records.data(),f.records.data(),f.records.size()*sizeof(Install)))
                throw std::runtime_error("replay records differ from capture");
            if (step<warmup) continue;
            if (i%perStep==0) stepTimes.push_back(stepDurations[step]);
            for (const auto& s:saved.samples) {
                classify.push_back(s.classify/1000.0); commit.push_back(s.commit/1000.0); prepare.push_back(s.prepare/1000.0);
                const uint64_t parts=std::accumulate(std::begin(s.classifyPhases),std::end(s.classifyPhases),uint64_t{0});
                const double residual=options.classifyDetail ? (int64_t(s.classify)-int64_t(parts))/1000.0 : 0;
                out<<trial<<','<<step<<','<<f.request.layer<<','<<f.request.group<<','<<s.row<<','<<options.workers<<','<<options.concurrency<<','
                    <<options.optimized<<','<<options.copyTopk<<','<<s.classify/1000.0<<','<<s.allocate/1000.0<<','<<s.prepare/1000.0<<','
                    <<s.commit/1000.0<<','<<s.copy/1000.0<<','<<s.detail[0]/1000.0<<','<<s.detail[1]/1000.0<<','<<s.detail[2]/1000.0<<','
                    <<saved.wall<<','<<stepDurations[step]<<','<<algorithm<<','<<prefetch<<','<<options.classify.distance<<','
                    <<options.classifyDetail<<','<<s.classifyPhases[0]/1000.0<<','<<s.classifyPhases[1]/1000.0<<','
                    <<s.classifyPhases[2]/1000.0<<','<<(s.classifyPhases[1]+s.classifyPhases[2])/1000.0<<','
                    <<s.classifyPhases[3]/1000.0<<','<<parts/1000.0<<','<<residual<<'\n';
            }
        }
    }
    out.flush(); if (!out) throw std::runtime_error("cannot write output CSV");
    std::cout<<"REMOTE_DU_REPLAY_OK requests="<<requests<<" layers="<<layers<<" workers="<<options.workers
        <<" concurrency="<<options.concurrency<<" classify_detail="<<options.classifyDetail
        <<" classify_algorithm="<<algorithm<<" classify_prefetch="<<prefetch
        <<" prefetch_distance="<<options.classify.distance<<" classify_p50_us="<<Percentile(classify,.5)
        <<" classify_p95_us="<<Percentile(classify,.95)<<" classify_max_us="<<Percentile(classify,1)
        <<" prepare_p50_us="<<Percentile(prepare,.5)<<" commit_p50_us="<<Percentile(commit,.5)
        <<" commit_p95_us="<<Percentile(commit,.95)<<" step_p50_us="<<Percentile(stepTimes,.5)<<std::endl;
    return 0;
} catch (const std::exception& e) { std::cerr<<"REMOTE_DU_REPLAY_FAILED "<<e.what()<<std::endl; return 1; }
