// SPDX-License-Identifier: Apache-2.0
#include "../host_offload/remote_store_binding.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <unistd.h>

static void Fails(const std::function<void()>& fn) {
    bool failed=false; try { fn(); } catch(const std::exception&) { failed=true; } assert(failed);
}
static void EmbeddedStore(const std::string& path) {
    using namespace remote_store;
    auto store=std::make_shared<Store>(path,Layout{2,2,512},64*kPageBytes);
    store->mapping()->PopulateForWrite();
    auto reserved=ReservePages("no-socket",store->id(),2,512,2,true,store);
    assert(reserved->mapping==store->mapping()); // 同一个VMA，而非重新mmap造成PTE再建立。
    Client local("no-socket",store->id(),store);
    ControlServer server(*store,"127.0.0.1",0);
    Client remote("127.0.0.1:"+std::to_string(server.port()));
    assert(local.id()==remote.id());
    Fails([&] { Client stale("no-socket",store->id()+1,store); });
    // 固定图row容量可大于实际Store请求配额；配额在真实CREATE时检查，不对PAD行收费。
    assert(ReservePages("no-socket",store->id(),2,512,3,true,store)->rows==3);
    const auto h=remote.Create(31,1,512);
    assert(local.Create(31,1,512)==h);
    const auto put=local.ReservePut(1,{{h,0,0},{h,1,0}});
    for(auto ref:put.refs) std::fill_n(reserved->mapping->data()+ref.offset,kPageBytes,uint8_t(43));
    assert(remote.CurrentDone({h})[0].pages==0);
    const auto done=local.CompletePutAndGetDone(put.id,true,{h,0});
    assert(done[0].pages==1 && !done[1].handle);
    auto bound=BindPages("no-socket",store->id(),2,512,{h,0},{done[0].version,0},reserved,store);
    assert(bound->mapping==store->mapping());
    Fails([&] { remote.Close({h}); }); // 本地lease和外部控制面共享权威状态。
    for(auto byte:remote.DebugRead(h,1,0,1).bytes) assert(byte==43);
    const auto failed=local.ReservePut(1,{{h,0,1},{h,1,1}});
    assert(local.CompletePutAndGetDone(failed.id,false,{h})[0].pages==1);
    store->mapping()->PopulateForWrite(); // 幂等，不能抹掉已写KV。
    for(auto byte:remote.DebugRead(h,0,0,1).bytes) assert(byte==43);
    bound.reset(); local.Close({h});
    local.Create(31,2,512);
    Fails([&] { local.Create(31,3,512); }); // capacity是整个固定cohort累计CREATE数。
    std::puts("REMOTE_STORE_EMBEDDED_OK no_internal_rpc=1 same_mapping=1 same_directory=1 atomic_done=1 quota=1");
}
static void DirectPut(const std::string& path) {
    using namespace remote_store;
    Store store(path,{2,4,512},64*kPageBytes);
    ControlServer server(store,"127.0.0.1",0);
    Client a("127.0.0.1:"+std::to_string(server.port())),b("127.0.0.1:"+std::to_string(server.port()));
    const auto ha=a.Create(11,1,512),hb=b.Create(22,1,512);
    const auto backing=a.Backing(); Mapping destination(backing.first,backing.second,false,-1,true);
    const auto ra=a.ReservePut(101,{{ha,0,0},{ha,1,0}});
    const auto rb=b.ReservePut(202,{{hb,0,0},{hb,1,0}});
    Fails([&] { a.Close({ha}); });
    Fails([&] { a.ReservePut(101,{{ha,0,0}}); });
    assert(a.CurrentDone({ha,hb})[0].pages==0);
    // 真实Store预留/共享映射/完成接口；CPU写入仅验证Host契约，不声称URMA已执行。
    for(auto ref:rb.refs) std::fill_n(destination.data()+ref.offset,kPageBytes,uint8_t(29));
    b.CompletePut(rb.id,true);
    assert(b.Wait({hb},{1},1000)[0].pages==1); // DP B不等仍未完成的DP A。
    Fails([&] { a.Wait({ha},{1},1); });
    for(auto ref:ra.refs) std::fill_n(destination.data()+ref.offset,kPageBytes,uint8_t(17));
    a.CompletePut(ra.id,true);
    assert(a.Wait({ha},{1},1000)[0].pages==1);
    Fails([&] { a.CompletePut(ra.id,true); });
    for(auto byte:a.DebugRead(ha,0,0,1).bytes) assert(byte==17);
    for(auto byte:b.DebugRead(hb,1,0,1).bytes) assert(byte==29);
    const auto failed=a.ReservePut(101,{{ha,0,1},{ha,1,1}});
    a.CompletePut(failed.id,false); // 调用方只有在真实DMA排空之后才能报告失败。
    assert(a.CurrentDone({ha})[0].pages==1);
    Fails([&] { a.Wait({ha},{2},1); });
    a.Close({ha,hb});
    std::puts("REMOTE_STORE_DIRECT_PUT_OK final_mapping=1 copying_not_ready=1 independent_writers=1 failure_not_ready=1");
}
static void Prefault(const std::string& path) {
    using namespace remote_store;
    const char* env=std::getenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT");
    const bool inherited=env; const std::string saved=env ? env:"";
    const uint64_t page=uint64_t(sysconf(_SC_PAGESIZE));
    auto aligned=[&](uint64_t bytes) { return (bytes+page-1)/page*page; };
    {
        Mapping writer(path,8*kPageBytes,true);
        std::fill(writer.data(),writer.data()+8*kPageBytes,uint8_t(37));
        Mapping reader(path,8*kPageBytes,false);
        setenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT","off",1);
        assert(reader.PrefaultPages({0},false)==0);
        setenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT","read",1);
        assert(reader.PrefaultPages({0,0},false)==aligned(kPageBytes));
        assert(reader.PrefaultPages({0},true)==0);
        assert(reader.PrefaultPages({kPageBytes},true)==aligned(2*kPageBytes)-aligned(kPageBytes));
        assert(reader.PrefaultPages({3*kPageBytes,2*kPageBytes},true)==aligned(4*kPageBytes)-aligned(2*kPageBytes));
        assert(reader.PrefaultPages({},true)==0);
        assert(reader.PrefaultPages({3*kPageBytes,0,kPageBytes},true)==0);
        Fails([&] { reader.PrefaultPages({8*kPageBytes},true); });
        for(uint64_t i=0;i<4*kPageBytes;++i) assert(reader.data()[i]==37);
        Mapping independent(path,8*kPageBytes,false);
        assert(independent.PrefaultPages({0},false)==aligned(kPageBytes));
    }
    if(inherited) setenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT",saved.c_str(),1);
    else unsetenv("REMOTE_OFFLOAD_DU_STORE_PREFAULT");
    unlink(path.c_str());
    std::fprintf(stderr,"REMOTE_STORE_PREFAULT_TEST_OK real_mapping=1 dedup=1 incremental=1 off=1 bytes_verified=1\n");
}
int main() {
    char temp[]="/tmp/remote-store-test-XXXXXX";
    const char* dir=mkdtemp(temp); assert(dir);
    const std::string path=std::string(dir)+"/backing";
    Prefault(std::string(dir)+"/prefault");
    DirectPut(std::string(dir)+"/direct");
    EmbeddedStore(std::string(dir)+"/embedded");
    unlink((std::string(dir)+"/embedded").c_str());
    unlink((std::string(dir)+"/direct").c_str());
    {
        remote_store::Store store(path,{2,4,67*128},160*remote_store::kPageBytes);
        remote_store::ControlServer a(store,"127.0.0.1",0),b(store,"127.0.0.1",0);
        const auto endpoint=[&](uint16_t p){return "127.0.0.1:"+std::to_string(p);};
        remote_store::Client writer(endpoint(a.port())),reader(endpoint(b.port()));
        assert(writer.id()==reader.id());
        auto h=writer.Create(1,1,512),h2=reader.Create(2,1,512);
        assert(h!=h2 && writer.Create(1,1,512)==h);
        Fails([&]{writer.Create(1,1,256);});
        std::vector<uint8_t> bytes(remote_store::kPageBytes,17);
        writer.Put(0,{h},{1},bytes.data(),bytes.size());
        Fails([&]{reader.Wait({h},{1},1);});
        auto wait=std::async(std::launch::async,[&]{return reader.Wait({h},{2},1000);});
        writer.Put(1,{h},{1},bytes.data(),bytes.size());
        writer.Put(0,{h},{0},bytes.data(),bytes.size());
        writer.Put(1,{h},{0},bytes.data(),bytes.size());
        auto done=wait.get(); assert(done.size()==1 && done[0].pages==2);
        auto snapshot=reader.Get(h,done[0].version);
        const auto debug=reader.DebugRead(h,1,0,2);
        assert(debug.done.version==done[0].version && !debug.closed && debug.bytes.size()==2*remote_store::kPageBytes);
        for(auto byte:debug.bytes) assert(byte==17);
        Fails([&]{reader.DebugRead(h,0,1,2);});
        Fails([&]{reader.DebugRead(h,2,0,1);});
        Fails([&]{reader.DebugRead(h,0,0,17);});
        Fails([&]{reader.DebugRead(h2,0,0,1);});
        remote_store::Mapping mapping(snapshot.backing,snapshot.backingBytes,false);
        for(auto ref:snapshot.refs) for(size_t i=0;i<remote_store::kPageBytes;++i) assert(mapping.data()[ref.offset+i]==17);
        reader.Lease(h,done[0].version,1);
        Fails([&]{writer.Close({h});});
        bytes.assign(bytes.size(),29);
        writer.Put(0,{h},{2},bytes.data(),bytes.size()); writer.Put(1,{h},{2},bytes.data(),bytes.size());
        auto newer=writer.Wait({h},{3},1000); assert(newer[0].version>done[0].version);
        assert(reader.Get(h,done[0].version).done.pages==2);
        Fails([&]{writer.Put(0,{h},{0},bytes.data(),bytes.size());});
        Fails([&]{remote_store::Client stale(endpoint(a.port()),writer.id()+1);});
        reader.Lease(h,done[0].version,-1); writer.Close({h,h2});
        Fails([&]{reader.Get(h,done[0].version);});
        const auto closed=reader.DebugRead(h,0,2,1);
        assert(closed.closed && closed.done.version==newer[0].version);
        for(auto byte:closed.bytes) assert(byte==29);
        assert(reader.DebugRead(h,0,0,1,done[0].version).done.pages==2);
        Fails([&]{reader.DebugRead(h,0,2,1,done[0].version);});
        Fails([&]{reader.DebugRead(999,0,0,1);});
        Fails([&]{reader.Lease(h,done[0].version,1);}); // debug不复活请求
        remote_store::Writer encoded; encoded.U32(0x04030201); assert(encoded.bytes[0]==1);
        remote_store::Reader decoded(encoded.bytes); assert(decoded.U32()==0x04030201); decoded.End();
        Fails([&]{decoded.U64();});
        // 真实 TCP PUT：64页大包和不足一批的3页，验证 sendmsg 多段及短写推进后的全部字节。
        const auto bulk=writer.Create(3,1,67*128);
        for(uint32_t layer=0;layer<2;++layer) for(uint32_t start=0;start<67;start+=64) {
            const uint32_t count=std::min(64u,67-start);
            std::vector<remote_store::Handle> handles(count,bulk);
            std::vector<uint32_t> pages(count);
            std::vector<uint8_t> data(count*remote_store::kPageBytes);
            for(uint32_t p=0;p<count;++p) {
                pages[p]=start+p;
                for(size_t i=0;i<remote_store::kPageBytes;++i)
                    data[p*remote_store::kPageBytes+i]=uint8_t(i+pages[p]*13+layer*31);
            }
            writer.Put(layer,handles,pages,data.data(),data.size());
            // PUT 返回即可复用调用者 buffer。
            std::fill(data.begin(),data.end(),0);
        }
        const auto bulkDone=reader.Wait({bulk},{67},1000);
        const auto bulkSnapshot=reader.Get(bulk,bulkDone[0].version);
        for(uint32_t layer=0;layer<2;++layer) for(uint32_t p=0;p<67;++p) {
            const auto ref=bulkSnapshot.refs[layer*67+p];
            for(size_t i=0;i<remote_store::kPageBytes;++i)
                assert(mapping.data()[ref.offset+i]==uint8_t(i+p*13+layer*31));
        }
        writer.Close({bulk});
        for(uint32_t layer=0;layer<2;++layer) for(uint32_t start=0;start<67;start+=16) {
            const auto chunk=reader.DebugRead(bulk,layer,start,std::min(16u,67-start),bulkDone[0].version);
            for(uint32_t p=0;p<chunk.count;++p) for(size_t i=0;i<remote_store::kPageBytes;++i)
                assert(chunk.bytes[p*remote_store::kPageBytes+i]==uint8_t(i+(start+p)*13+layer*31));
        }
    }
    unlink(path.c_str()); rmdir(dir);
    std::puts("REMOTE_STORE_TEST_OK ports=2 clients=2 full_bytes_verified=1 bulk_pages=67");
}
