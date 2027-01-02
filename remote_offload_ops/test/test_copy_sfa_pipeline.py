"""抽取生产方法验证事件生命周期和 completion 缓存；不模拟设备流水时延。"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h"


def method(name):
    text=SOURCE.read_text()
    start=text.index("__aicore__ inline void "+name+"(")
    begin=text.index("{",start)
    depth=1
    end=begin+1
    while depth:
        depth+=(text[end]=="{")-(text[end]=="}")
        end+=1
    return text[start:end].replace("__aicore__","").replace("__gm__","")


def execute(source):
    # 保持原有 CPU 方法检查；设备打点关闭，不模拟 MarkStamp 或设备流水。
    source = "#define SFA_MARKSTAMP 0\n#define SFA_STAMP(...) ((void)0)\n" + source
    with tempfile.TemporaryDirectory(prefix="copy-sfa-pipeline-") as directory:
        binary=str(Path(directory)/"probe")
        command=[os.environ.get("CXX","c++"),"-std=c++17","-O2","-x","c++","-","-o",binary]
        print("REPRODUCE_COMMAND: "+shlex.join(command)+"  # stdin: extracted production methods",flush=True)
        subprocess.run(command,input=source,text=True,check=True)
        print("REPRODUCE_COMMAND: "+shlex.join([binary]),flush=True)
        subprocess.run([binary],check=True)


class CopySfaPipelineTest(unittest.TestCase):
    def test_actual_load_plan_compact_offsets_and_errors(self):
        execute('#include "'+str(ROOT/'aiv_urma/remote_du_protocol.h')+'"\n'+r'''
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>
enum class HardEvent {S_MTE2,MTE2_S};
template<class T> struct GlobalTensor {
    T* p; void SetGlobalBuffer(T* x) {p=x;}
    GlobalTensor operator[](uint32_t i) {return {p+i};}
};
struct DataCopyExtParams {uint32_t a,b,c,d,e;};
template<class T> struct DataCopyPadExtParams {bool a; int b,c,d;};
unsigned copies=0;
void DataCopyPad(std::vector<uint32_t>& dst,GlobalTensor<uint32_t> src,
    DataCopyExtParams c,DataCopyPadExtParams<uint32_t>) {
    assert(c.b<=8192 && c.b>0); ++copies;
    dst.resize(c.b/4); std::memcpy(dst.data(),src.p,c.b);
}
struct Probe {
    bool planLoaded_=false;
    uint64_t error_=0,reply_=0,stats_[16]{};
    uint32_t b_=0,q_=0,missCount_=0;
    int s2m2_=0,m2s_=1,waits=0;
    std::vector<uint32_t> ordinals_;
    void Wait() {++waits;}
    uint64_t Clock() {return 0;}
    template<HardEvent E> void Fence(int) {}
''' + method("LoadPlan") + r'''
};
int main() {
    static_assert(remote_du::kRecordsOffset==512);
    static_assert(remote_du::kPayloadOffset==2097664);
    static_assert(offsetof(remote_du::Response,version)==32);
    static_assert(offsetof(remote_du::Response,routesOffset)==40);
    static_assert(offsetof(remote_du::Response,metadataBytes)==44);
    std::vector<uint64_t> memory(remote_du::kPayloadOffset/8);
    auto* base=reinterpret_cast<uint8_t*>(memory.data());
    auto* h=reinterpret_cast<remote_du::Response*>(base);
    auto* offsets=reinterpret_cast<uint32_t*>(base+remote_du::kPlanOffsetsOffset);
    h->version=remote_du::kVersion; h->missCount=1600;
    for (uint32_t count:{0U,100U,400U,500U,2048U}) {
        uint32_t n=0;
        for (uint32_t b=0;b<16;++b) {
            offsets[b*5]=n;
            for (uint32_t q=0;q<4;++q) {n+=count;offsets[b*5+q+1]=n;}
        }
        h->routeCount=n;
        h->routesOffset=remote_du::Align64(remote_du::kRecordsOffset+h->missCount*sizeof(remote_du::Install));
        h->metadataBytes=remote_du::Align64(h->routesOffset+uint64_t(n)*4);
        auto* routes=reinterpret_cast<uint32_t*>(base+h->routesOffset);
        for (uint32_t i=0;i<n;++i) routes[i]=i|remote_du::kInstallBit;
        for (uint32_t b=0;b<32;++b) for (uint32_t q=0;q<4;++q) {
            Probe p; p.reply_=reinterpret_cast<uint64_t>(base); p.b_=b;p.q_=q;p.missCount_=count;
            unsigned before=copies;
            p.LoadPlan(); assert(!p.error_ && p.planLoaded_ && p.waits==1);
            assert(copies==before+(count!=0));
            for (uint32_t i=0;i<count;++i) assert(p.ordinals_[i]==routes[offsets[(b%16)*5+q]+i]);
            p.LoadPlan(); assert(p.waits==1); // 不重复读取同 query plan。
        }
    }
    Probe p; p.reply_=reinterpret_cast<uint64_t>(base); p.missCount_=1;
    p.LoadPlan(); assert(p.error_==0x3406); // query miss 数不一致。
    p.error_=0; p.missCount_=2048; h->metadataBytes=remote_du::kPayloadOffset+64;
    p.LoadPlan(); assert(p.error_==0x3406);
    p.error_=0; h->metadataBytes=remote_du::Align64(h->routesOffset+uint64_t(h->routeCount)*4);
    --h->routesOffset; p.LoadPlan(); assert(p.error_==0x3406);
}
''')

    def test_actual_raw_methods_wait_only_on_reused_buffer(self):
        execute(r'''
#include <cassert>
#include <cstdint>
#include <vector>
enum class HardEvent { MTE3_MTE2, MTE2_MTE3 };
bool pending[2]{};
std::vector<int> waits;
template<HardEvent E> void SetFlag(int id) {assert(!pending[id]); pending[id]=true;}
template<HardEvent E> void WaitFlag(int id) {assert(pending[id]); pending[id]=false; waits.push_back(id);}
template<class T> struct LocalTensor {
    uintptr_t address;
    void* GetPhyAddr() {return reinterpret_cast<void*>(address);}
    template<class K> LocalTensor<K> ReinterpretCast() {return {address};}
    LocalTensor operator[](uint32_t offset) {return {address+offset*sizeof(T)};}
};
template<class T> struct GlobalTensor {void SetGlobalBuffer(T*) {}};
struct DataCopyExtParams {int a,b,c,d,e;};
void DataCopyPad(GlobalTensor<uint8_t>,LocalTensor<uint8_t>,DataCopyExtParams p) {assert(p.b==656);}
constexpr uint32_t kRawStride=672;
struct Probe {
    uint64_t firstRawAddress_=0,error_=0,stats_[16]{},installDst_[16]{};
    bool rawKnown_=false,installPending_[2]{},hasInstall_=false;
    uint32_t rawIndex_=0,installed_=0;
    int m3m2_[2]{0,1},m2m3_=2;
    uint64_t Clock() {return 0;}
    void PrepareInstall(uint32_t) {} // 本检查仅覆盖 raw 事件，目的地址由 chunk 预置。
    template<HardEvent E> void Fence(int) {}
''' + "template<class K>\n"+method("AcquireRaw")+"\ntemplate<class K>\n"+method("Install")+method("DrainRaw") + r'''
    void chunk(uintptr_t address,bool install) {
        LocalTensor<uint8_t> raw{address};
        AcquireRaw(raw);
        hasInstall_=install;
        installDst_[0]=0x10000;
        Install(raw,1);
    }
};
int main() {
    Probe p;
    p.chunk(0,true); assert(waits.empty()); // UB 地址 0 也合法，不能作为未初始化标志。
    p.chunk(10752,true); assert(waits.empty()); // B 不等 A。
    p.chunk(0,true); assert((waits==std::vector<int>{0}));
    p.chunk(0,false); assert((waits==std::vector<int>{0,0})); // 不假设分配器交替。
    p.chunk(0,false); assert(waits.size()==2); // 纯 hit 不新增事件。
    p.chunk(10752,true); assert((waits==std::vector<int>{0,0,1}));
    p.DrainRaw(); assert((waits==std::vector<int>{0,0,1,1}));
    p.DrainRaw(); assert(waits.size()==4 && !pending[0] && !pending[1]);
    p.error_=1; p.chunk(0,true); p.DrainRaw(); assert(waits.size()==4);
    p.error_=0;
    for (int query=0;query<4;++query) {
        for (int chunk=0;chunk<5;++chunk) p.chunk((chunk%2)*10752,chunk>=2);
        // query 切换不能重置 raw 安装事件；下一 query 继续使用原两份 UB。
        p.installed_=0;
    }
    p.DrainRaw(); assert(!pending[0] && !pending[1]);
}
''')

    def test_actual_wait_once_per_generation_and_request_offsets(self):
        execute(r'''
#include <cassert>
#include <cstdint>
using GM_ADDR=uint8_t*;
constexpr uint32_t kRawUbCommandSlots=8;
constexpr uint64_t kCompletionTimeoutCycles=8;
namespace remote_du {
struct Response {uint64_t generation; uint32_t status,missCount,version=2;};
constexpr uint32_t kVersion=2;
constexpr uint32_t kOffsetsOffset=64,kRecordsOffset=256,kPayloadOffset=512,kMaxMisses=131072;
}
unsigned reads=0,publishAt=0;
uint64_t ticks=0,publishValue=0;
uint64_t GetSystemCycle() {return ++ticks;}
void RefreshCompletion(uint64_t address) {
    if (++reads==publishAt) *reinterpret_cast<uint64_t*>(address)=publishValue;
}
template<class T> struct Tensor {void SetGlobalBuffer(T*) {}};
struct Probe {
    bool ready_=false;
    uint32_t b_=0,begin_=0,end_=0,update_=0;
    uint64_t gen_=1,error_=0,completion_=0,reply_=0,stats_[16]{};
    uint64_t observedGeneration_[8]{},observedError_[8]{};
    Tensor<int32_t> recordGm_; Tensor<uint8_t> payload_;
    uint64_t Clock() {return ticks;}
''' + method("Wait") + r'''
    void request(uint32_t b,uint64_t gen) {b_=b;gen_=gen;ready_=false;error_=0;Wait();}
};
int main() {
    alignas(64) uint8_t reply[1024]{};
    auto* h=reinterpret_cast<remote_du::Response*>(reply);
    auto* offsets=reinterpret_cast<uint32_t*>(reply+remote_du::kOffsetsOffset);
    for (unsigned i=0;i<=16;++i) offsets[i]=i*100;
    h->generation=1; h->missCount=1600; h->version=remote_du::kVersion;
    uint64_t completion=0;
    Probe p; p.reply_=reinterpret_cast<uint64_t>(reply); p.completion_=reinterpret_cast<uint64_t>(&completion);
    publishAt=3; publishValue=1;
    p.request(0,1); assert(p.ready_ && !p.error_ && reads==3);
    assert(p.begin_==0 && p.end_==100);
    completion=0; // 缓存命中后绝不能重新读 completion。
    for(unsigned q=0;q<4;++q) for(unsigned b=0;b<16;++b) {
        p.request(b,1); assert(p.ready_ && !p.error_ && reads==3);
        assert(p.begin_==b*100 && p.end_==(b+1)*100);
    }
    h->generation=2; completion=2;
    p.request(16,2); assert(p.ready_ && reads==4 && p.begin_==0);
    h->generation=1; p.request(0,1); assert(p.ready_ && reads==4); // 两组状态独立。
    h->generation=9; completion=9;
    p.request(0,9); assert(p.ready_ && reads==5); // slot 相同但 generation 不同，重新确认。
    h->generation=10; h->status=7; completion=10;
    p.request(16,10); assert(p.error_==7 && reads==6);
    p.request(17,10); assert(p.error_==7 && reads==6);
    h->status=0; completion=0;
    p.request(0,17); assert(p.error_==0x3402 && !p.ready_);
    const auto n=reads;
    p.request(1,17); assert(p.error_==0x3402 && reads==n); // 超时也不逐 query 重等 5s。
}
''')


if __name__=="__main__": unittest.main()
