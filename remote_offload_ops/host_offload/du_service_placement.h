// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_placement.h"
#include <algorithm>
#include <map>
#include <set>
#if defined(__linux__)
#include <dirent.h>
#endif

namespace remote_du {
// 仅由 wrapper 启动阶段使用；整物理核分配，不改变 worker 或 SQ/CQ 热路径。
struct ServiceCore { int node; std::vector<uint32_t> cpus; };
struct ServicePlacement {
    std::vector<uint32_t> primary, siblings, poll;
    std::set<int> nodes;
    bool pollShared=false;
};
inline std::vector<uint32_t> ParseTopologyList(const std::string& text) {
    std::vector<uint32_t> out; std::istringstream in(text); std::string item;
    while(std::getline(in,item,',')) {
        const auto dash=item.find('-');
        const auto first=uint32_t(std::stoul(item));
        const auto last=dash==std::string::npos ? first : uint32_t(std::stoul(item.substr(dash+1)));
        if(last<first || last>=1048576) throw std::runtime_error("invalid sysfs CPU range");
        for(auto cpu=first;cpu<=last;++cpu) out.push_back(cpu);
    }
    std::sort(out.begin(),out.end());
    return out;
}
inline std::vector<ServiceCore> AllowedServiceCores(int numaNode=-1) {
#if defined(__linux__)
    // 与生产 BindAndReport 相同的 CPU_SETSIZE 上限；不默默截断允许集合。
    cpu_set_t allowed; CPU_ZERO(&allowed);
    if(sched_getaffinity(0,sizeof(allowed),&allowed))
        throw std::runtime_error("cannot read allowed CPUs (check CPU_SETSIZE/cpuset)");
    std::set<std::vector<uint32_t>> seen;
    std::vector<ServiceCore> cores;
    for(uint32_t cpu=0;cpu<CPU_SETSIZE;++cpu) {
        if(!CPU_ISSET(cpu,&allowed)) continue;
        const auto siblings=CpuAttribute(cpu,"topology/thread_siblings_list");
        if(siblings=="unknown") throw std::runtime_error("cannot read CPU thread_siblings_list");
        const auto all=ParseTopologyList(siblings);
        if(all.empty() || !std::binary_search(all.begin(),all.end(),cpu))
            throw std::runtime_error("missing CPU sibling topology");
        if(!seen.insert(all).second || all.front()<=1) continue; // 排除0/1所在的整个物理核。
        ServiceCore core{0,{}};
        for(auto sibling:all) if(sibling<CPU_SETSIZE && CPU_ISSET(sibling,&allowed)) core.cpus.push_back(sibling);
        const auto path="/sys/devices/system/cpu/cpu"+std::to_string(cpu);
        DIR* dir=opendir(path.c_str());
        if(!dir) throw std::runtime_error("cannot read CPU NUMA topology");
        // 无 NUMA 的 Linux 没有 node 链接，按单节点0处理。
        while(auto* entry=readdir(dir)) {
            const std::string name=entry->d_name;
            if(name.size()>4 && name.compare(0,4,"node")==0 &&
                name.find_first_not_of("0123456789",4)==std::string::npos)
                core.node=std::stoi(name.substr(4));
        }
        closedir(dir);
        if(numaNode<0 || core.node==numaNode) cores.push_back(std::move(core));
    }
    return cores;
#else
    (void)numaNode;
    throw std::runtime_error("--cpu-affinity auto requires Linux CPU/NUMA topology");
#endif
}

inline void RestrictServiceCpus(const std::vector<ServiceCore>& cores) {
#if defined(__linux__)
    cpu_set_t mask; CPU_ZERO(&mask);
    for(const auto& core:cores) for(auto cpu:core.cpus) CPU_SET(cpu,&mask);
    if(sched_setaffinity(0,sizeof(mask),&mask))
        throw std::runtime_error("cannot restrict Store/DU to allowed NUMA CPUs");
#else
    (void)cores;
    throw std::runtime_error("--numa-node requires Linux CPU affinity support");
#endif
}

inline std::vector<ServicePlacement> AllocateServices(const std::vector<ServiceCore>& cores,
                                                       uint32_t services,uint32_t workers) {
    // 保留全部 worker SMT 对；poll 优先独占，剩余核不足才与本服务 worker0 共用逻辑 CPU。
    if(!workers || workers>32) throw std::invalid_argument("auto affinity needs --du-workers 1..32");
    std::map<int,std::vector<ServiceCore>> remaining;
    size_t pairs=0;
    for(const auto& core:cores) {
        remaining[core.node].push_back(core);
        pairs+=core.cpus.size()>=2;
    }
    if(pairs<size_t(services)*workers)
        throw std::runtime_error("not enough allowed physical cores/SMT pairs for all DU ports (CPU0/1 excluded)");
    std::vector<ServicePlacement> result;
    for(uint32_t service=0;service<services;++service) {
        ServicePlacement p;
        const size_t reserve=size_t(services-service-1)*workers;
        // best-fit优先完整单NUMA，避免拆散后续DU可用的大节点。
        int chosen=-1; size_t best=cores.size()+1;
        for(const auto& [node,list]:remaining) {
            const size_t count=std::count_if(list.begin(),list.end(),[](const auto& c){return c.cpus.size()>=2;});
            const size_t pollPair=list.size()==count ? 1 : 0;
            if(count>=workers && list.size()>=workers+1 && pairs>=workers+pollPair+reserve && list.size()<best) {
                chosen=node; best=list.size();
            }
        }
        // 没有能同时容纳 worker+poll 的节点时，仍尽量保持 worker 单 NUMA。
        if(chosen<0) for(const auto& [node,list]:remaining) {
            const size_t count=std::count_if(list.begin(),list.end(),[](const auto& c){return c.cpus.size()>=2;});
            if(count>=workers && list.size()<best) { chosen=node; best=list.size(); }
        }
        const auto takeWorker=[&](int node) {
            auto& list=remaining.at(node);
            auto it=std::find_if(list.begin(),list.end(),[](const auto& c){return c.cpus.size()>=2;});
            p.primary.push_back(it->cpus[0]); p.siblings.push_back(it->cpus[1]); p.nodes.insert(node);
            list.erase(it); --pairs; // SMT>2时其它兄弟也不分配给其他角色。
        };
        if(chosen>=0) {
            for(uint32_t w=0;w<workers;++w) takeWorker(chosen);
        } else {
            // 容量不足才跨NUMA；优先耗用SMT对最多的节点，减少跨节点数量。
            while(p.primary.size()<workers) {
                int node=-1; size_t most=0;
                for(const auto& [n,list]:remaining) {
                    const size_t count=std::count_if(list.begin(),list.end(),[](const auto& c){return c.cpus.size()>=2;});
                    if(count>most) { node=n; most=count; }
                }
                const size_t take=std::min(most,workers-p.primary.size());
                for(size_t w=0;w<take;++w) takeWorker(node);
            }
        }
        // poll优先同NUMA，其次其它节点；能用单逻辑CPU的物理核就不消耗SMT对。
        bool found=false;
        for(int local=1;local>=0 && !found;--local) for(int pair=0;pair<=1 && !found;++pair) {
            for(auto& [node,list]:remaining) {
                if(bool(p.nodes.count(node))!=bool(local)) continue;
                auto it=std::find_if(list.begin(),list.end(),[&](const auto& c){return (c.cpus.size()>=2)==bool(pair);});
                if(it==list.end() || (pair && pairs<=reserve)) continue;
                p.poll.push_back(it->cpus[0]); p.nodes.insert(node); pairs-=pair;
                list.erase(it); found=true; break;
            }
        }
        if(!found) { p.poll.push_back(p.primary.front()); p.pollShared=true; }
        result.push_back(std::move(p));
    }
    return result;
}

inline std::string CpuList(const std::vector<uint32_t>& cpus) {
    std::string text;
    for(auto cpu:cpus) { if(!text.empty()) text+=','; text+=std::to_string(cpu); }
    return text;
}
// 保持手工模式原样；auto要求只给数量，防止同一CPU列表被复制给每个子进程。
inline uint32_t AutoServiceWorkers(const std::vector<std::string>& args) {
    uint32_t workers=0,concurrency=1,poll=1,gather=0;
    for(size_t i=0;i<args.size();++i) {
        const auto& arg=args[i];
        if(arg=="--gather-cpus" || arg=="--du-sibling-cpus" || arg=="--poll-cpus")
            throw std::invalid_argument("auto affinity accepts counts only; remove explicit CPU lists");
        if(arg!="--du-workers" && arg!="--du-concurrency" && arg!="--poll-threads" && arg!="--gather-threads") continue;
        if(i+1==args.size()) throw std::invalid_argument("missing CPU/thread count");
        const auto key=arg; const auto value=args[++i];
        if(value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
            throw std::invalid_argument("invalid CPU/thread count");
        const auto n=std::stoul(value);
        if(!n || n>32) throw std::invalid_argument("auto affinity thread counts must be 1..32");
        if(key=="--du-workers") workers=n;
        else if(key=="--du-concurrency") concurrency=n;
        else if(key=="--poll-threads") poll=n;
        else gather=n;
    }
    if(!workers || concurrency>2 || workers>concurrency*16)
        throw std::invalid_argument("auto affinity requires explicit --du-workers <= 16 * --du-concurrency (1|2)");
    if(poll!=1) throw std::invalid_argument("current DU supports exactly one poll thread per port; use --poll-threads 1");
    if(gather && gather!=workers) throw std::invalid_argument("auto affinity requires --gather-threads == --du-workers, or omit it");
    return workers;
}
inline void AppendServicePlacement(std::vector<std::string>& args,const ServicePlacement& p) {
    args.insert(args.end(),{"--gather-threads",std::to_string(p.primary.size()),
        "--gather-cpus",CpuList(p.primary),"--du-sibling-cpus",CpuList(p.siblings),
        "--poll-threads","1","--poll-cpus",CpuList(p.poll)});
    if(p.pollShared) args.push_back("--du-poll-shared-core");
}
} // namespace remote_du
