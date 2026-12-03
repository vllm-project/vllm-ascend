#include "kernel_operator.h"
#include <cstdint>
using namespace AscendC;

namespace {
__aicore__ inline int Aligned(int n) { return ((n+31)/32)*32; }

template<class T>
__aicore__ inline void Load(LocalTensor<T> dst,GlobalTensor<T> src,int n) {
    DataCopyExtParams copy{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
    DataCopyPadExtParams<T> padding{false,0,0,0};
    DataCopyPad(dst,src,copy,padding);
}
template<class T>
__aicore__ inline void Store(GlobalTensor<T> dst,LocalTensor<T> src,int n) {
    DataCopyExtParams copy{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
    DataCopyPad(dst,src,copy);
}
template<HardEvent event> __aicore__ inline void WaitPipe() {
    auto flag=static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(flag);WaitFlag<event>(flag);
}
}
__global__ __aicore__ void ReliefEdgeKernel(GM_ADDR hist_addr, GM_ADDR plan_addr,
    GM_ADDR avail_addr, GM_ADDR ow_addr, int g, int experts, int edges, int nw, int passes) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> hist_buf,plan_buf,load_buf,mass_buf,ow_buf,flag_buf;
    pipe.InitBuffer(hist_buf,Aligned(experts*4));
    pipe.InitBuffer(plan_buf,Aligned((experts+4*edges)*4));
    pipe.InitBuffer(load_buf,Aligned(g*8));pipe.InitBuffer(mass_buf,Aligned((edges+1)*8));
    pipe.InitBuffer(ow_buf,Aligned((nw+1)*4));pipe.InitBuffer(flag_buf,32);
    auto h=hist_buf.Get<int32_t>();auto plan=plan_buf.Get<int32_t>();
    auto loads=load_buf.Get<int64_t>();auto masses=mass_buf.Get<int64_t>();
    auto weights=ow_buf.Get<float>();auto flag=flag_buf.Get<int32_t>();
    GlobalTensor<int32_t> hg,pg,ag;GlobalTensor<float> wg;
    hg.SetGlobalBuffer((__gm__ int32_t*)hist_addr);pg.SetGlobalBuffer((__gm__ int32_t*)plan_addr);
    ag.SetGlobalBuffer((__gm__ int32_t*)avail_addr);wg.SetGlobalBuffer((__gm__ float*)ow_addr);
    Load(h,hg,experts);Load(plan,pg,experts+4*edges);WaitPipe<HardEvent::MTE2_S>();
    bool valid=true;
    for (int r=0;r<g;++r) loads.SetValue(r,0);
    for (int k=0;k<nw;++k) weights.SetValue(k,0.5f);
    for (int e=0;e<experts;++e) {
        const int r=plan.GetValue(e);const int count=h.GetValue(e);
        if (count<0) valid=false;
        else loads.SetValue(r,loads.GetValue(r)+(static_cast<int64_t>(count)<<20));
    }
    if (valid) {
        for (int j=0;j<edges;++j) {
            const int offset=experts+4*j;const int u=plan.GetValue(offset),v=plan.GetValue(offset+1);
            const int e=plan.GetValue(offset+2);const int64_t half=static_cast<int64_t>(h.GetValue(e))<<19;
            masses.SetValue(j,half);
            loads.SetValue(u,loads.GetValue(u)-half); loads.SetValue(v,loads.GetValue(v)+half);
        }
        for (int p=0;p<passes;++p) {
            for (int j=0;j<edges;++j) {
                const int offset=experts+4*j;const int u=plan.GetValue(offset),v=plan.GetValue(offset+1);
                const int e=plan.GetValue(offset+2);
                const int64_t lu=loads.GetValue(u),lv=loads.GetValue(v),gap=lu-lv;
                const int64_t mass=masses.GetValue(j);const int64_t tok=static_cast<int64_t>(h.GetValue(e))<<20;
                const int64_t available=gap>0?mass:tok-mass;
                const int64_t half=(gap>=0?gap:-gap)>>1;
                const int64_t amount=half<available?half:available;
                if(amount>1) {
                    const int64_t signed_amount=gap>0?amount:-amount;
                    loads.SetValue(u,lu-signed_amount);loads.SetValue(v,lv+signed_amount);
                    masses.SetValue(j,mass-signed_amount);
                }
            }
        }
        for(int j=0;j<edges;++j) {
            const int off=experts+4*j,e=plan.GetValue(off+2),slot=plan.GetValue(off+3);
            const int64_t tok=static_cast<int64_t>(h.GetValue(e))<<20;
            if(tok>0) weights.SetValue(slot,static_cast<float>(masses.GetValue(j))/static_cast<float>(tok));
        }
    }
    flag.SetValue(0,valid?1:0);
    WaitPipe<HardEvent::S_MTE3>();
    if(nw>0) Store(wg,weights,nw);
    SetAtomicAdd<int32_t>();Store(ag,flag,1);DisableDmaAtomic();
}
extern "C" void route_relief_from_hist(GM_ADDR hist,GM_ADDR plan,GM_ADDR avail,GM_ADDR weights,
    int ranks,int experts,int edges,int slots,int passes,void* stream) {
    ReliefEdgeKernel<<<1,nullptr,stream>>>(hist,plan,avail,weights,ranks,experts,edges,slots,passes);
}

// Multi-replica Relief solve: one mass per replica entry (replica-mass simplex).
// plan words = replica_start[E+1] | replica_rank[T] | replica_slot[T] | move_a[M] | move_b[M]
// (T=entries, K=1 entries carry slot=-1; every expert must keep K_e in [1,4]).
// Loads are built from the uniform shares themselves ((h[e]<<20)/K_e), so the
// simplex invariant sum(mass)==tok holds by construction; K=2 shares equal the
// binary kernel's half init exactly (h[e]<<19). Moves run serially, expert order.
__global__ __aicore__ void ReliefReplicaKernel(GM_ADDR hist_addr, GM_ADDR plan_addr,
    GM_ADDR avail_addr, GM_ADDR ow_addr, int g, int experts, int entries, int moves,
    int nw, int passes) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> hist_buf,plan_buf,load_buf,mass_buf,owner_buf,ow_buf,flag_buf;
    pipe.InitBuffer(hist_buf,Aligned(experts*4));
    pipe.InitBuffer(plan_buf,Aligned((experts+1+2*entries+2*moves)*4));
    pipe.InitBuffer(load_buf,Aligned(g*8));
    pipe.InitBuffer(mass_buf,Aligned((entries+1)*8));
    pipe.InitBuffer(owner_buf,Aligned((entries+1)*4));
    pipe.InitBuffer(ow_buf,Aligned((nw+1)*4));
    pipe.InitBuffer(flag_buf,32);
    auto h=hist_buf.Get<int32_t>();auto plan=plan_buf.Get<int32_t>();
    auto loads=load_buf.Get<int64_t>();auto masses=mass_buf.Get<int64_t>();
    auto owner=owner_buf.Get<int32_t>();auto weights=ow_buf.Get<float>();auto flag=flag_buf.Get<int32_t>();
    GlobalTensor<int32_t> hg,pg,ag;GlobalTensor<float> wg;
    hg.SetGlobalBuffer((__gm__ int32_t*)hist_addr);pg.SetGlobalBuffer((__gm__ int32_t*)plan_addr);
    ag.SetGlobalBuffer((__gm__ int32_t*)avail_addr);wg.SetGlobalBuffer((__gm__ float*)ow_addr);
    const int words=experts+1+2*entries+2*moves;
    Load(h,hg,experts);Load(plan,pg,words);WaitPipe<HardEvent::MTE2_S>();
    bool valid=true;
    for (int r=0;r<g;++r) loads.SetValue(r,0);
    for (int k=0;k<nw;++k) weights.SetValue(k,0.5f);
    for (int e=0;e<experts;++e) {
        const int s0=plan.GetValue(e),s1=plan.GetValue(e+1);
        const int count=h.GetValue(e);
        if (count<0 || s0>=s1 || s1>entries || (s1-s0)>4) { valid=false; continue; }
        const int64_t share=(static_cast<int64_t>(count)<<20)/(s1-s0);
        for (int j=s0;j<s1;++j) {
            const int rank=plan.GetValue(experts+1+j);
            const int slot=plan.GetValue(experts+1+entries+j);
            owner.SetValue(j,e);masses.SetValue(j,share);
            if (rank<0 || rank>=g || slot<-1 || slot>=nw) { valid=false; continue; }
            loads.SetValue(rank,loads.GetValue(rank)+share);
        }
    }
    if (valid) {
        const int move_base=experts+1+2*entries;
        for (int p=0;p<passes;++p) {
            for (int m=0;m<moves;++m) {
                const int a=plan.GetValue(move_base+m),b=plan.GetValue(move_base+moves+m);
                if (a<0 || a>=entries || b<0 || b>=entries || a==b) continue;
                const int ra=plan.GetValue(experts+1+a),rb=plan.GetValue(experts+1+b);
                const int64_t gap=loads.GetValue(ra)-loads.GetValue(rb);
                if (gap==0) continue;
                const int sender=gap>0?a:b,receiver=gap>0?b:a;
                const int64_t half=(gap>0?gap:-gap)>>1;
                const int64_t mass=masses.GetValue(sender);
                const int64_t amount=half<mass?half:mass;
                if (amount>1) {
                    const int rs=plan.GetValue(experts+1+sender),rr=plan.GetValue(experts+1+receiver);
                    loads.SetValue(rs,loads.GetValue(rs)-amount);
                    loads.SetValue(rr,loads.GetValue(rr)+amount);
                    masses.SetValue(sender,mass-amount);
                    masses.SetValue(receiver,masses.GetValue(receiver)+amount);
                }
            }
        }
        for (int j=0;j<entries;++j) {
            const int slot=plan.GetValue(experts+1+entries+j);
            if (slot>=0) {
                const int64_t tok=static_cast<int64_t>(h.GetValue(owner.GetValue(j)))<<20;
                if (tok>0) weights.SetValue(slot,static_cast<float>(masses.GetValue(j))/static_cast<float>(tok));
            }
        }
    }
    flag.SetValue(0,valid?1:0);
    WaitPipe<HardEvent::S_MTE3>();
    if(nw>0) Store(wg,weights,nw);
    SetAtomicAdd<int32_t>();Store(ag,flag,1);DisableDmaAtomic();
}
extern "C" void route_relief_from_hist_multi(GM_ADDR hist,GM_ADDR plan,GM_ADDR avail,GM_ADDR weights,
    int ranks,int experts,int entries,int moves,int slots,int passes,void* stream) {
    ReliefReplicaKernel<<<1,nullptr,stream>>>(hist,plan,avail,weights,ranks,experts,entries,moves,slots,passes);
}
