// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
namespace remote_du {
inline std::string CpuAttribute(uint32_t cpu, const std::string& path)
{
    std::ifstream in("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/"+path);
    std::string s; std::getline(in,s); return s.empty() ? "unknown" : s;
}
inline void CheckCpuList(const std::vector<uint32_t>& cpus)
{
    for (size_t i=0;i<cpus.size();++i) for (size_t j=0;j<i;++j) {
        if (cpus[i]==cpus[j]) throw std::invalid_argument("duplicate worker CPU");
        const auto siblings=CpuAttribute(cpus[i],"topology/thread_siblings_list");
        if (siblings!="unknown" && siblings==CpuAttribute(cpus[j],"topology/thread_siblings_list"))
            throw std::invalid_argument("worker CPUs share a physical core");
    }
}
inline std::string LlcCpus(uint32_t cpu) {
    for (uint32_t i=0;i<8;++i) {
        const auto path="cache/index"+std::to_string(i)+"/";
        if (CpuAttribute(cpu,path+"level")=="3") return CpuAttribute(cpu,path+"shared_cpu_list");
    }
    return "unknown";
}
// 仅放宽 poll 与本服务主 worker 同一逻辑 CPU 的重叠；worker 间仍必须物理核隔离。
inline void CheckPollPlacement(const std::vector<uint32_t>& primary,
                               const std::vector<uint32_t>& poll,bool allowShared) {
    auto placement=primary;
    for(auto cpu:poll) {
        bool shared=false;
        if(allowShared) for(auto worker:primary) if(cpu==worker) { shared=true; break; }
        if(!shared) placement.push_back(cpu);
    }
    CheckCpuList(placement);
}
// 显式一一配对，只允许 helper 与自己的主 worker 共核，不放宽主 worker 间的约束。
inline void CheckSiblingCpus(const std::vector<uint32_t>& primary,const std::vector<uint32_t>& siblings,
                             uint32_t workers) {
    if (primary.size()<workers || siblings.size()!=workers)
        throw std::invalid_argument("need one explicit sibling CPU per DU worker and explicit primary CPUs");
    CheckCpuList(siblings);
    for (uint32_t w=0;w<workers;++w) {
        const auto group=CpuAttribute(primary[w],"topology/thread_siblings_list");
        if (primary[w]==siblings[w] || group=="unknown" ||
            group!=CpuAttribute(siblings[w],"topology/thread_siblings_list"))
            throw std::invalid_argument("DU helper must be a distinct hardware sibling of its primary CPU");
    }
}
inline std::vector<uint32_t> ResolveSiblingCpus(const std::vector<uint32_t>& primary,
    const std::vector<uint32_t>& explicitCpus,uint32_t workers) {
    // 纯 CPU 单测允许双方均不绑核；Pool 建链入口要求显式主核列表。
    if (primary.empty() && explicitCpus.empty()) return {};
    auto result=explicitCpus;
    if (result.empty()) {
        if (primary.size()<workers) throw std::invalid_argument("need one CPU per active DU worker");
        for (uint32_t w=0;w<workers;++w) result.push_back(primary[w]+1);
    }
    CheckSiblingCpus(primary,result,workers);
    return result;
}
// 只在启动调用；显式绑核失败不继续输出性能结果。
inline void BindAndReport(const char* role, uint32_t worker, int cpu)
{
#if defined(__linux__)
    cpu_set_t actual; CPU_ZERO(&actual);
    if (cpu>=0) {
        if (cpu>=CPU_SETSIZE) throw std::invalid_argument("CPU exceeds CPU_SETSIZE");
        cpu_set_t wanted; CPU_ZERO(&wanted); CPU_SET(cpu,&wanted);
        const int rc=pthread_setaffinity_np(pthread_self(),sizeof(wanted),&wanted);
        if (rc) throw std::runtime_error("pthread_setaffinity_np error="+std::to_string(rc));
    }
    if (pthread_getaffinity_np(pthread_self(),sizeof(actual),&actual))
        throw std::runtime_error("pthread_getaffinity_np failed");
    if (cpu>=0 && (CPU_COUNT(&actual)!=1 || !CPU_ISSET(cpu,&actual)))
        throw std::runtime_error("affinity readback mismatch");
    std::ostringstream mask;
    for (int c=0;c<CPU_SETSIZE;++c) if (CPU_ISSET(c,&actual)) mask<<c<<',';
    const int current=sched_getcpu();
    unsigned actualCpu=0,numa=0;
    const bool haveNuma=syscall(SYS_getcpu,&actualCpu,&numa,nullptr)==0;
    std::fprintf(stderr,"CPU_PLACEMENT role=%s worker=%u tid=%ld requested=%d effective=%s current=%d numa=%d package=%s core=%s siblings=%s llc_cpus=%s\n",
        role,worker,syscall(SYS_gettid),cpu,mask.str().c_str(),current,haveNuma ? int(numa) : -1,
        CpuAttribute(current,"topology/physical_package_id").c_str(),
        CpuAttribute(current,"topology/core_id").c_str(),
        CpuAttribute(current,"topology/thread_siblings_list").c_str(),
        LlcCpus(current).c_str());
#else
    if (cpu>=0) throw std::runtime_error("explicit affinity requires Linux");
    (void)role; (void)worker;
#endif
}
} // namespace remote_du
