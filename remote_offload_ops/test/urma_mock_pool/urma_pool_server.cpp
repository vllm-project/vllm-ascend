// SPDX-License-Identifier: Apache-2.0
#include "../../host_offload/remote_store_control.h"
#include "../../host_offload/du_service_placement.h"
#include "../../host_offload/numa_memory.h"
#include "../../host_offload/shared_gather.h"
#include <csignal>
#include <cstdio>
#include <set>
#include <sstream>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
namespace {
volatile sig_atomic_t stopped=0;
void Stop(int) { stopped=1; }
struct Children {
    std::vector<pid_t> pids;
    void Drain() {
        for(auto pid:pids) if(pid>0) kill(pid,SIGTERM);
        for(auto& pid:pids) if(pid>0) {
            while(waitpid(pid,nullptr,0)<0 && errno==EINTR) {}
            pid=0;
        }
    }
    ~Children() { Drain(); }
};
std::vector<uint16_t> Ports(const std::string& list) {
    std::vector<uint16_t> ports; std::istringstream in(list); std::string item;
    while(std::getline(in,item,',')) {
        const auto n=std::stoul(item); if(!n || n>65535) throw std::invalid_argument("invalid port");
        ports.push_back(uint16_t(n));
    }
    return ports;
}
std::vector<std::string> Values(const std::string& list,const std::string& option) {
    if(list.empty() || list.back()==',') throw std::invalid_argument(option+" requires a nonempty comma-separated list");
    std::vector<std::string> values; std::istringstream in(list); std::string item;
    while(std::getline(in,item,',')) {
        if(item.empty()) throw std::invalid_argument(option+" contains an empty entry");
        values.push_back(item);
    }
    return values;
}
std::string TracePath(std::string path,uint16_t port,bool multiple) {
    const auto suffix=std::to_string(port);
    bool replaced=false;
    for(size_t pos=0;(pos=path.find("{port}",pos))!=std::string::npos;pos+=suffix.size()) {
        path.replace(pos,6,suffix); replaced=true;
    }
    if(multiple && !replaced) {
        const auto slash=path.find_last_of('/'),dot=path.find_last_of('.');
        const auto name=slash==std::string::npos ? 0 : slash+1;
        path.insert(dot!=std::string::npos && dot>name ? dot : path.size(),"."+suffix);
    }
    return path;
}
void PrintCommand(const std::vector<std::string>& args,const std::string& storeThp,const std::string& prefault,
                  const std::string& storeNodes) {
    std::printf("REPRODUCE_COMMAND: env REMOTE_OFFLOAD_STORE_THP=%s REMOTE_OFFLOAD_DU_STORE_PREFAULT=%s "
        "REMOTE_OFFLOAD_STORE_NUMA_NODES=%s",storeThp.c_str(),prefault.c_str(),storeNodes.c_str());
    for(const auto& arg:args) {
        std::printf(" '");
        for(char c:arg) { if(c=='\'') std::printf("'\\''"); else std::putchar(c); }
        std::putchar('\'');
    }
    std::putchar('\n'); std::fflush(stdout);
}
}
int main(int argc,char** argv) {
    int result=0;
    try {
        remote_store::Layout layout;
        std::string path,ip="0.0.0.0",control="19080",duPorts,poolBinary,affinity="manual",eidList;
        std::string storeThp=remote_store::StoreThpMode();
        std::string prefault=remote_store::DuStorePrefaultMode();
        std::string storeNodes=remote_store::StoreNumaNodes();
        std::string storeMode="shared";
        std::string gatherScheduler="port";
        uint64_t bytes=1ULL<<30;
        bool traceLifecycle=false,dryRun=false,explicitAffinity=false;
        int numaNode=-1;
        std::vector<std::string> poolArgs,duDevices,duEidIndices;
        for(int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="--") { while(++i<argc) poolArgs.emplace_back(argv[i]); break; }
            if(arg=="--trace-lifecycle") { traceLifecycle=true; continue; }
            if(arg=="--dry-run") { dryRun=true; continue; }
            if(arg=="--help") {
                std::puts("urma_pool_server --backing /absolute/new-file --store-bytes BYTES --payload-layers L "
                    "--requests R --source-capacity C --store-ports 19080[,19081] [--bind-ip IP] [--trace-lifecycle] "
                    "[--cpu-affinity manual|auto] [--numa-node N] [--dry-run] [--eid-list FILE] "
                    "[--store-thp default|madvise|never] [--du-store-prefault read|off] "
                    "[--store-numa-nodes local|0,1,2,3] "
                    "[--store-mode shared|embedded] "
                    "[--gather-scheduler port|shared] "
                    "[--du-devices DEV0,DEV1 --du-eid-indices INDEX0,INDEX1] "
                    "[--du-ports 19090,19091 --pool-binary /path/urma_mock_pool -- pool-options]\n"
                    "auto: specify --du-workers N --du-concurrency 1|2 after --; --poll-threads defaults to 1 per port; "
                    "omit CPU lists and --gather-threads. poll prefers a dedicated core, shares worker0 if cores are insufficient. "
                    "dry-run creates no Store and starts no children.\n"
                    "store-mode embedded: one Store port per DU port, paired by list index; independent .du-PORT backing. "
                    "requests use ceiling division; store-bytes remain a global total, split and rounded down by layer/page. "
                    "Each child populates and registers its entire arena at startup; no per-PUT MR or internal TCP.\n"
                    "du-devices/du-eid-indices: paired Host device/index lists, assigned round-robin in du-ports order; "
                    "cannot combine with --eid-list or child --device/--urma-device/--eid-index.\n"
                    "numa-node: one Store/backing per instance; implies auto CPU placement within this node/taskset. "
                    "Requires new tmpfs backing; binds Store/children memory and shared backing before PUT. "
                    "Use separate instances/ports/backing for other nodes.\n"
                    "store-numa-nodes: local keeps the original memory policy (wrapper default); a node list "
                    "interleaves only Store backing before population/MR, without changing CPU placement. "
                    "Readers inherit the same policy; no page migration or NUMA fallback on invalid nodes.\n"
                    "store-thp: advise only tmpfs KV backing and DU read mappings, not command/reply/L3; "
                    "default leaves the mapping policy unchanged. Does not reserve hugetlb pages or change system settings.\n"
                    "du-reply-pages=hugetlb-2m: all DU WRITE source arenas use reserved 2MiB hugepages, "
                    "fully populated before MR registration; no small-page fallback. Reserve pages on the CPU NUMA node.\n"
                    "du-store-prefault: default read; populate only bound PUT_DONE KV pages in each DU reader, "
                    "once per mapping plus new pages at REFRESH; off disables prefault, not mapping reuse.\n"
                    "gather-scheduler shared: same-wrapper/NUMA worker borrowing, 128-token tasks; "
                    "requires --numa-node and child --du-pipeline-mib > 0. Keeps port DU/SQ/CQ owners. "
                    "Creates retained BACKING.gather IPC metadata and wrapper-owned hugetlb reply memfd; no additional workers.\n"
                    "child --du-overlap-csv FILE: expands {port}; otherwise adds .PORT before the extension for multiple ports."); return 0;
            }
            if(i+1==argc) throw std::invalid_argument("missing option value");
            std::string value=argv[++i];
            if(arg=="--backing")path=value;
            else if(arg=="--store-mode")storeMode=value;
            else if(arg=="--gather-scheduler")gatherScheduler=value;
            else if(arg=="--store-thp")storeThp=remote_store::StoreThpMode(value.c_str());
            else if(arg=="--du-store-prefault")prefault=remote_store::DuStorePrefaultMode(value.c_str());
            else if(arg=="--store-numa-nodes") {
                if(value.empty()) throw std::invalid_argument("--store-numa-nodes requires local or node IDs");
                storeNodes=remote_store::StoreNumaNodes(value.c_str());
            }
            else if(arg=="--store-bytes")bytes=std::stoull(value);
            else if(arg=="--payload-layers")layout.layers=uint32_t(std::stoul(value));
            else if(arg=="--requests")layout.requests=uint32_t(std::stoul(value));
            else if(arg=="--source-capacity")layout.capacity=uint32_t(std::stoul(value));
            else if(arg=="--store-ports")control=value;
            else if(arg=="--du-ports")duPorts=value;
            else if(arg=="--du-devices")duDevices=Values(value,arg);
            else if(arg=="--du-eid-indices")duEidIndices=Values(value,arg);
            else if(arg=="--pool-binary")poolBinary=value;
            else if(arg=="--bind-ip")ip=value;
            else if(arg=="--cpu-affinity") { affinity=value; explicitAffinity=true; }
            else if(arg=="--numa-node") {
                if(value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
                    throw std::invalid_argument("--numa-node requires a nonnegative node ID");
                numaNode=std::stoi(value);
            }
            else if(arg=="--eid-list")eidList=value;
            else throw std::invalid_argument("unknown server option: "+arg);
        }
        if(!dryRun && (path.empty() || path[0]!='/')) throw std::invalid_argument("--backing requires a new absolute path");
        auto ports=Ports(control); if(ports.empty()) throw std::invalid_argument("need Store port");
        auto dus=Ports(duPorts); if(!dus.empty() && poolBinary.empty()) throw std::invalid_argument("need --pool-binary");
        if(storeMode!="shared" && storeMode!="embedded") throw std::invalid_argument("--store-mode must be shared or embedded");
        const bool embedded=storeMode=="embedded";
        if(gatherScheduler!="port" && gatherScheduler!="shared")
            throw std::invalid_argument("--gather-scheduler must be port or shared");
        if(gatherScheduler=="shared" && (numaNode<0 || dus.empty() || dus.size()>remote_du::SharedGather::kPorts))
            throw std::invalid_argument("shared Gather needs --numa-node and 1..16 local DU ports");
        if(gatherScheduler=="shared") for(size_t i=0;i<poolArgs.size();++i) {
            if(poolArgs[i].rfind("--du-gather-",0)==0)
                throw std::invalid_argument("--du-gather-* is wrapper-owned; use --gather-scheduler shared");
            if(poolArgs[i]=="--du-pipeline-mib" && (i+1==poolArgs.size() || poolArgs[i+1]=="0"))
                throw std::invalid_argument("shared Gather requires --du-pipeline-mib > 0");
        }
        if(embedded && (dus.empty() || ports.size()!=dus.size()))
            throw std::invalid_argument("embedded Store requires one Store port per DU port in the same order");
        std::set<uint16_t> uniquePorts;
        for(auto p:ports) if(!uniquePorts.insert(p).second) throw std::invalid_argument("duplicate Store port");
        for(auto p:dus) if(!uniquePorts.insert(p).second) throw std::invalid_argument("duplicate or conflicting DU port");
        if(!layout.layers || !layout.requests || !bytes) throw std::invalid_argument("Store capacity must be positive");
        const uint64_t arenaUnit=uint64_t(layout.layers)*remote_store::kPageBytes;
        const uint64_t localBytes=embedded ? bytes/dus.size()/arenaUnit*arenaUnit:bytes;
        const uint32_t localRequests=embedded ? uint32_t((uint64_t(layout.requests)+dus.size()-1)/dus.size()):layout.requests;
        if(!localBytes) throw std::invalid_argument("Store byte quota cannot hold one page per layer per DU");
        if(gatherScheduler=="shared") std::printf("MEMPOOL_GATHER_PLAN scheduler=shared ports=%zu "
            "arena_bytes=%llu arena_scope=tmpfs_metadata task_tokens=128 numa=%d extra_workers=0\n",dus.size(),
            (unsigned long long)remote_du::SharedGather::ArenaBytes(uint32_t(dus.size())),numaNode);
        uint32_t replyContexts=1;
        for(size_t i=0;i<poolArgs.size();++i) if(poolArgs[i]=="--du-concurrency") {
            if(i+1==poolArgs.size() || (poolArgs[i+1]!="1" && poolArgs[i+1]!="2"))
                throw std::invalid_argument("--du-concurrency must be 1 or 2");
            replyContexts=uint32_t(std::stoul(poolArgs[++i]));
        }
        if(gatherScheduler=="shared") replyContexts=remote_du::SharedGather::kContexts;
        const auto replyBytes=remote_du::ReplyMemory::RoundBytes(replyContexts*remote_du::kReplyStride+4096);
        std::printf("MEMPOOL_REPLY_PLAN pages=hugetlb-2m page_bytes=%llu ports=%zu contexts=%u "
            "bytes_per_port=%llu total_bytes=%llu hugepages=%llu numa=%d fallback=0 dry_run=%u\n",
            (unsigned long long)remote_du::ReplyMemory::kPageBytes,dus.size(),replyContexts,
            (unsigned long long)replyBytes,(unsigned long long)(replyBytes*dus.size()),
            (unsigned long long)(replyBytes*dus.size()/remote_du::ReplyMemory::kPageBytes),numaNode,unsigned(dryRun));
        std::printf("MEMPOOL_STORE_PLAN mode=%s requests=%u per_du_requests=%u effective_requests=%llu "
            "total_bytes=%llu per_du_bytes=%llu unused_bytes=%llu quota_borrowing=0\n",storeMode.c_str(),layout.requests,
            localRequests,(unsigned long long)(embedded ? uint64_t(localRequests)*dus.size():layout.requests),
            (unsigned long long)bytes,(unsigned long long)localBytes,
            (unsigned long long)(embedded ? bytes-localBytes*dus.size():0));
        if(!duDevices.empty() || !duEidIndices.empty()) {
            if(duDevices.size()!=duEidIndices.size() || dus.size()<duDevices.size())
                throw std::invalid_argument("--du-devices and --du-eid-indices must have equal lengths, no larger than --du-ports");
            if(!eidList.empty()) throw std::invalid_argument("--du-devices cannot combine with --eid-list");
            for(const auto& arg:poolArgs) {
                for(const std::string option:{"--device","--urma-device","--eid-index","--eid-list"})
                    if(arg==option || arg.rfind(option+"=",0)==0)
                        throw std::invalid_argument("--du-devices cannot combine with child "+option);
            }
            for(auto& index:duEidIndices) {
                if(index.find_first_not_of("0123456789")!=std::string::npos || std::stoull(index)>UINT32_MAX)
                    throw std::invalid_argument("--du-eid-indices entries must be decimal uint32 values");
                index=std::to_string(std::stoull(index));
            }
        }
        if(affinity!="manual" && affinity!="auto") throw std::invalid_argument("--cpu-affinity must be manual or auto");
        if(numaNode>=0) {
            if(explicitAffinity && affinity!="auto") throw std::invalid_argument("--numa-node requires auto CPU affinity");
            affinity="auto";
        }
        std::vector<remote_du::ServicePlacement> placements;
        std::vector<remote_du::ServiceCore> cores;
        if(affinity=="auto") {
            if(dus.empty()) throw std::invalid_argument("auto affinity requires --du-ports");
            const auto workers=remote_du::AutoServiceWorkers(poolArgs);
            cores=remote_du::AllowedServiceCores(numaNode);
            if(cores.empty()) throw std::invalid_argument("no allowed physical cores in selected NUMA node/cpuset");
            placements=remote_du::AllocateServices(cores,dus.size(),workers);
        }
        if(numaNode>=0) std::printf("MEMPOOL_NUMA_PLAN node=%d policy=bind backing=%s store_ports=%s du_ports=%s dry_run=%u\n",
            numaNode,path.c_str(),control.c_str(),duPorts.c_str(),unsigned(dryRun));
        std::printf("MEMPOOL_STORE_NUMA_PLAN policy=%s nodes=%s cpu_node=%d migration=0 dry_run=%u\n",
            storeNodes=="local" ? "local":"interleave",storeNodes.c_str(),numaNode,unsigned(dryRun));
        std::printf("MEMPOOL_THP_PLAN mode=%s scope=store_backing_and_du_readers system_policy_unchanged=1 dry_run=%u\n",
            storeThp.c_str(),unsigned(dryRun));
        std::printf("MEMPOOL_PREFAULT_PLAN mode=%s scope=du_reader_bound_pages mapping_reuse=1 dry_run=%u\n",
            prefault.c_str(),unsigned(dryRun));
        // 在创建backing、开放端口、spawn之前一次性检查并打印全部资源分配。
        std::vector<std::vector<std::string>> commands;
        for(size_t i=0;i<dus.size();++i) {
            std::vector<std::string> args={poolBinary,"--hold-seconds","86400"};
            args.insert(args.end(),poolArgs.begin(),poolArgs.end());
            for(size_t a=1;a<args.size();++a) if(args[a]=="--du-overlap-csv") {
                if(a+1==args.size() || args[a+1].empty()) throw std::invalid_argument("--du-overlap-csv requires a path");
                ++a; args[a]=TracePath(args[a],dus[i],dus.size()>1);
            }
            if(!eidList.empty()) args.insert(args.end(),{"--eid-list",eidList});
            if(!duDevices.empty()) {
                const auto endpoint=i%duDevices.size();
                args.insert(args.end(),{"--device",duDevices[endpoint],"--eid-index",duEidIndices[endpoint]});
                std::printf("MEMPOOL_URMA_PLAN control_port=%u device=%s eid_index=%s\n",
                    unsigned(dus[i]),duDevices[endpoint].c_str(),duEidIndices[endpoint].c_str());
            }
            if(affinity=="auto") {
                const auto& p=placements[i];
                remote_du::AppendServicePlacement(args,p);
                std::string nodes;
                for(auto node:p.nodes) { if(!nodes.empty()) nodes+=','; nodes+=std::to_string(node); }
                std::printf("MEMPOOL_CPU_PLAN port=%u numa=%s workers=%zu helpers=%zu poll_threads=1 "
                    "primary=%s siblings=%s poll=%s cross_numa=%u poll_shared=%u\n",unsigned(dus[i]),nodes.c_str(),
                    p.primary.size(),p.siblings.size(),remote_du::CpuList(p.primary).c_str(),
                    remote_du::CpuList(p.siblings).c_str(),remote_du::CpuList(p.poll).c_str(),unsigned(p.nodes.size()>1),unsigned(p.pollShared));
                if(p.pollShared) std::fprintf(stderr,
                    "MEMPOOL_CPU_WARNING port=%u no spare poll core; sharing worker0 cpu=%u (DU algorithm unchanged)\n",
                    unsigned(dus[i]),p.poll.front());
                if(p.nodes.size()>1) std::fprintf(stderr,
                    "MEMPOOL_CPU_WARNING port=%u allocation spans NUMA nodes=%s; check memory placement\n",
                    unsigned(dus[i]),nodes.c_str());
            }
            args.insert(args.end(),{"--store-endpoint","127.0.0.1:"+std::to_string(ports[embedded ? i:0]),
                "--control-port",std::to_string(dus[i])});
            if(gatherScheduler=="shared") args.insert(args.end(),{"--du-gather-shared",path+".gather",
                "--du-gather-slot",std::to_string(i),"--du-gather-ports",std::to_string(dus.size())});
            if(embedded) {
                args.insert(args.end(),{"--embedded-store-backing",path+".du-"+std::to_string(dus[i]),
                    "--embedded-store-bytes",std::to_string(localBytes),
                    "--embedded-store-requests",std::to_string(localRequests),
                    "--embedded-store-layers",std::to_string(layout.layers),
                    "--embedded-store-capacity",std::to_string(layout.capacity),
                    "--embedded-store-port",std::to_string(ports[i]),"--embedded-store-ip",ip});
                if(traceLifecycle) args.push_back("--embedded-store-trace");
                if(numaNode>=0) args.insert(args.end(),{"--embedded-store-numa",std::to_string(numaNode)});
            }
            PrintCommand(args,storeThp,prefault,storeNodes); commands.push_back(std::move(args));
        }
        if(dryRun) { std::puts("MEMPOOL_DRY_RUN_OK no_store=1 no_children=1"); return 0; }
        remote_store::ValidateStoreNumaNodes(storeNodes);
        if(setenv("REMOTE_OFFLOAD_STORE_NUMA_NODES",storeNodes.c_str(),1))
            throw std::runtime_error("cannot propagate Store NUMA memory policy");
        if(setenv("REMOTE_OFFLOAD_STORE_THP",storeThp.c_str(),1))
            throw std::runtime_error("cannot propagate Store THP policy to DU children");
        if(setenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT",prefault.c_str(),1))
            throw std::runtime_error("cannot propagate DU prefault policy");
        if(numaNode>=0) {
            remote_du::RestrictServiceCpus(cores);
            remote_store::BindNumaMemory(numaNode); // 由后续Store RPC线程和DU子进程继承。
        }
        std::unique_ptr<remote_store::Store> store;
        if(!embedded) store=std::make_unique<remote_store::Store>(path,layout,bytes,numaNode);
        std::unique_ptr<remote_du::ReplyMemory> sharedReply; // 比 children 更早声明：先 drain，再释放大页。
        if(gatherScheduler=="shared") {
            std::vector<remote_du::SharedGather::Source> sources;
            for(auto port:dus) sources.push_back({embedded ? path+".du-"+std::to_string(port):path,
                embedded ? localBytes:bytes,port,embedded && prefault=="read"});
            sharedReply=remote_du::SharedGather::Create(path+".gather",sources);
        }
        if(numaNode>=0) std::printf("MEMPOOL_NUMA_BOUND node=%d thread_policy=bind shared_backing_policy=%s "
            "store_nodes=%s migration=0\n",numaNode,storeNodes=="local" ? "bind":"interleave",storeNodes.c_str());
        std::vector<std::unique_ptr<remote_store::ControlServer>> servers;
        if(store) for(auto port:ports) servers.emplace_back(new remote_store::ControlServer(*store,ip,port,traceLifecycle));
        Children children; // 异常路径也必须先停 DU，再销毁 Store/control server。
        signal(SIGINT,Stop); signal(SIGTERM,Stop);
        for(size_t i=0;i<dus.size();++i) {
            auto& args=commands[i]; const auto port=dus[i];
            std::vector<char*> raw; for(auto& a:args)raw.push_back(a.data()); raw.push_back(nullptr);
            pid_t pid; int rc=posix_spawn(&pid,poolBinary.c_str(),nullptr,nullptr,raw.data(),environ);
            if(rc) throw std::runtime_error("cannot spawn URMA service");
            children.pids.push_back(pid);
            std::printf("MEMPOOL_DU_SPAWN pid=%ld control_port=%u store_port=%u\n",
                static_cast<long>(pid),unsigned(port),unsigned(ports[embedded ? i:0])); std::fflush(stdout);
        }
        std::printf("MEMPOOL_READY store=%llu backing=%s control_ports=%s du_ports=%s\n",
            static_cast<unsigned long long>(store ? store->id():0),path.c_str(),control.c_str(),duPorts.c_str()); std::fflush(stdout);
        while(!stopped) {
            for(size_t i=0;i<children.pids.size();++i) {
                auto& pid=children.pids[i]; int status=0;
                if(pid<=0 || waitpid(pid,&status,WNOHANG)!=pid) continue;
                std::fprintf(stderr,"URMA service exited pid=%ld control_port=%u exit_code=%d signal=%d; stopping wrapper\n",
                    static_cast<long>(pid),unsigned(dus[i]),WIFEXITED(status)?WEXITSTATUS(status):-1,
                    WIFSIGNALED(status)?WTERMSIG(status):0);
                pid=0; result=1; stopped=1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        // 子服务先 drain 并退出，Store 控制/映射在此期间仍存活。
        children.Drain();
        for(auto& server:servers)server->Stop();
    } catch(const std::exception& e) { std::fprintf(stderr,"MEMPOOL_ERROR %s\n",e.what()); result=1; }
    return result;
}
