// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <linux/magic.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace remote_store {
// 仅Store backing使用；不改变poll/worker绑核及线程私有内存策略。
inline std::vector<unsigned> ParseStoreNumaNodes(const std::string& value) {
    if(value=="local") return {};
    if(value.empty() || value.back()==',')
        throw std::invalid_argument("Store NUMA nodes must be local or a comma-separated node list");
    std::vector<unsigned> nodes;
    std::istringstream input(value); std::string item;
    while(std::getline(input,item,',')) {
        if(item.empty() || item.find_first_not_of("0123456789")!=std::string::npos)
            throw std::invalid_argument("invalid Store NUMA node: "+item);
        const auto node=std::stoull(item);
        if(node>std::numeric_limits<unsigned>::max())
            throw std::invalid_argument("Store NUMA node is too large: "+item);
        nodes.push_back(unsigned(node));
    }
    std::sort(nodes.begin(),nodes.end());
    if(std::adjacent_find(nodes.begin(),nodes.end())!=nodes.end())
        throw std::invalid_argument("duplicate Store NUMA nodes");
    return nodes;
}
inline std::string StoreNumaNodes(const char* value=nullptr) {
    if(!value) value=std::getenv("REMOTE_OFFLOAD_STORE_NUMA_NODES");
    const auto nodes=ParseStoreNumaNodes(value && *value ? value:"local");
    if(nodes.empty()) return "local";
    std::string out;
    for(auto node:nodes) { if(!out.empty()) out+=','; out+=std::to_string(node); }
    return out;
}
inline bool NumaListContains(const std::string& list,unsigned node) {
    std::istringstream input(list); std::string item;
    while(std::getline(input,item,',')) {
        const auto dash=item.find('-');
        const auto first=std::stoull(item.substr(0,dash));
        const auto last=dash==std::string::npos ? first:std::stoull(item.substr(dash+1));
        if(first<=node && node<=last) return true;
    }
    return false;
}
inline void ValidateStoreNumaNodes(const std::string& value) {
    const auto nodes=ParseStoreNumaNodes(value);
    if(nodes.empty()) return;
#if defined(__linux__)
    std::string online,allowed,line;
    std::ifstream sysfs("/sys/devices/system/node/online"),status("/proc/self/status");
    sysfs>>online;
    while(std::getline(status,line)) if(line.compare(0,18,"Mems_allowed_list:")==0) {
        std::istringstream field(line.substr(18)); field>>allowed; break;
    }
    if(online.empty() || allowed.empty())
        throw std::runtime_error("cannot read online/allowed NUMA nodes for Store interleave");
    for(auto node:nodes) {
        if(!NumaListContains(online,node))
            throw std::runtime_error("Store NUMA node "+std::to_string(node)+" is offline; online="+online);
        if(!NumaListContains(allowed,node))
            throw std::runtime_error("Store NUMA node "+std::to_string(node)+" is outside cpuset; Mems_allowed_list="+allowed);
    }
#else
    throw std::runtime_error("Store NUMA interleave requires Linux");
#endif
}
inline void InterleaveStoreMemory(const std::string& value,void* address,size_t bytes) {
    ValidateStoreNumaNodes(value);
#if defined(__linux__)
    const auto nodes=ParseStoreNumaNodes(value);
    if(nodes.empty()) throw std::logic_error("interleave needs explicit Store NUMA nodes");
    constexpr size_t bits=sizeof(unsigned long)*8;
    std::vector<unsigned long> mask(size_t(nodes.back())/bits+1,0);
    for(auto node:nodes) mask[node/bits]|=1UL<<(node%bits);
    const unsigned long maxnode=mask.size()*bits+1UL;
    // 在首次预触/MR之前设置共享tmpfs策略；不迁移已经使用或注册的页面。
    if(syscall(SYS_mbind,address,bytes,MPOL_INTERLEAVE|MPOL_F_STATIC_NODES,mask.data(),maxnode,0))
        throw std::runtime_error("mbind Store interleave nodes="+value+": "+std::strerror(errno));
#else
    (void)address; (void)bytes;
#endif
}
// 仅启动阶段使用；不迁移已有页，不在PUT/Get热路径改变策略。
inline void BindNumaMemory(int node,void* address=nullptr,size_t bytes=0) {
#if defined(__linux__)
    constexpr size_t bits=sizeof(unsigned long)*8;
    std::vector<unsigned long> mask(size_t(node)/bits+1,0);
    mask[size_t(node)/bits]|=1UL<<(size_t(node)%bits);
    // Linux get_nodes()先将maxnode减一，再读取对应位数；传node+1会截掉目标位。
    // 按已分配mask的完整位宽+1传入，node处于机器字边界时也不会丢位或越界读。
    const unsigned long maxnode=mask.size()*bits+1UL;
    const long rc=address
        ? syscall(SYS_mbind,address,bytes,MPOL_BIND|MPOL_F_STATIC_NODES,mask.data(),maxnode,0)
        : syscall(SYS_set_mempolicy,MPOL_BIND|MPOL_F_STATIC_NODES,mask.data(),maxnode);
    if(rc) throw std::runtime_error(std::string(address ? "mbind backing" : "set_mempolicy")+
        " failed for NUMA node="+std::to_string(node)+": "+std::strerror(errno));
#else
    (void)node; (void)address; (void)bytes;
    throw std::runtime_error("--numa-node requires Linux NUMA policy support");
#endif
}

inline void RequireTmpfsBacking(int fd) {
#if defined(__linux__)
    struct statfs info{};
    if(fstatfs(fd,&info) || info.f_type!=TMPFS_MAGIC)
        throw std::runtime_error("--numa-node requires new tmpfs backing (e.g. /dev/shm); regular MAP_SHARED files do not support this shared NUMA policy");
#else
    (void)fd;
    throw std::runtime_error("--numa-node requires Linux tmpfs");
#endif
}
} // namespace remote_store
