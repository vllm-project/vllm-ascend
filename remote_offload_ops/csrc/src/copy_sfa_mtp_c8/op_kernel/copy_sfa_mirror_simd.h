// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "copy_sfa_index_config.h"
#include "aiv_urma/remote_du_protocol.h"

namespace copy_sfa {
using namespace AscendC;
constexpr uint32_t kMirrorSimdMarker=0x53494d44; // profile v4 word25：SIMD
constexpr uint32_t kMirrorWindowWords=1024,kMirrorRecordCache=1024;
static_assert(remote_du::kInstallWords==3 && sizeof(remote_du::Install)==12,
    "SIMD mirror requires the Pool v3 install triple");

// 不排序、不构造逐patch的Scalar地址；三元组的AoS拆解和合法性检查均在Vector执行。
// error保存整轮累计结果；非法输入被Apply的mask排除，最后统一报告，不能破坏数学握手。
__simd_vf__ inline void ValidateMirrorRecords(__ubuf__ int32_t* records,
    __ubuf__ float* error,uint32_t count,uint32_t capacity,uint32_t slots) {
    namespace V=MicroAPI;
    auto all=V::CreateMask<int32_t,V::MaskPattern::ALL>();
    V::RegTensor<int32_t> lane,token,slot,victim;
    V::RegTensor<uint32_t> ti,si,vi;
    V::RegTensor<float> bad,zero,one,acc;
    V::Duplicate(zero,0.0f); V::Duplicate(one,1.0f);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(acc,error);
    V::Arange(lane,int32_t(0)); V::Muls(lane,lane,int32_t(3),all);
    ti=reinterpret_cast<V::RegTensor<uint32_t>&>(lane);
    V::Adds(si,ti,uint32_t(1),all); V::Adds(vi,ti,uint32_t(2),all);
    for (uint32_t i=0;i<count;i+=64) {
        uint32_t n=count-i; auto active=V::UpdateMask<int32_t>(n);
        V::Gather(token,records+i*3,ti,active);
        V::Gather(slot,records+i*3,si,active);
        V::Gather(victim,records+i*3,vi,active);
        V::MaskReg valid,tmp;
        V::Compares<int32_t,CMPMODE::GE>(valid,token,0,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,token,int32_t(capacity),active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::GE>(tmp,slot,0,active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,slot,int32_t(slots),active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::GE>(tmp,victim,-1,active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,victim,int32_t(capacity),active); V::And(valid,valid,tmp,active);
        V::Select(bad,zero,one,valid); V::Select(bad,bad,zero,active);
        V::Max(acc,acc,bad,all);
    }
    V::Reduce<V::ReduceType::MAX,float,float,V::MaskMergeMode::ZEROING>(acc,acc,all);
    V::StoreAlign(error,acc,all);
}

// Scatter的目标是UB窗口，索引单位为int32元素；不把GM地址传给SIMD Scatter。
// Pool保证真正victims/new_tokens不相交且各自唯一；token==victim为原位hit重传，
// 不修改mirror，也不引入同一SIMD调用中的Scatter WAW依赖。
template<bool ResidentInput>
__simd_vf__ inline void ApplyMirrorWindow(__ubuf__ int32_t* window,
    __ubuf__ int32_t* records,uint32_t count,uint32_t first,uint32_t words,
    uint32_t capacity,uint32_t slots) {
    namespace V=MicroAPI;
    auto all=V::CreateMask<int32_t,V::MaskPattern::ALL>();
    V::RegTensor<int32_t> lane,token,slot,victim,offset,minus;
    V::RegTensor<uint32_t> ti,si,vi;
    V::Arange(lane,int32_t(0)); V::Muls(lane,lane,int32_t(3),all);
    ti=reinterpret_cast<V::RegTensor<uint32_t>&>(lane);
    V::Adds(si,ti,uint32_t(1),all); V::Adds(vi,ti,uint32_t(2),all); V::Duplicate(minus,-1);
    for (uint32_t i=0;i<count;i+=64) {
        uint32_t n=count-i; auto active=V::UpdateMask<int32_t>(n);
        V::Gather(token,records+i*3,ti,active); V::Gather(slot,records+i*3,si,active);
        V::Gather(victim,records+i*3,vi,active);
        V::MaskReg valid,tmp,selected;
        V::Compares<int32_t,CMPMODE::GE>(valid,token,0,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,token,int32_t(capacity),active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::GE>(tmp,slot,0,active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,slot,int32_t(slots),active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::GE>(tmp,victim,-1,active); V::And(valid,valid,tmp,active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,victim,int32_t(capacity),active); V::And(valid,valid,tmp,active);
        if constexpr (ResidentInput) {
            V::Compare<int32_t,CMPMODE::NE>(tmp,token,victim,active); V::And(valid,valid,tmp,active);
        }
        V::Compares<int32_t,CMPMODE::GE>(selected,victim,int32_t(first),active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,victim,int32_t(first+words),active);
        V::And(selected,selected,tmp,active); V::And(selected,selected,valid,active);
        V::Adds(offset,victim,-int32_t(first),active);
        V::Scatter(window,minus,reinterpret_cast<V::RegTensor<uint32_t>&>(offset),selected);
        V::Compares<int32_t,CMPMODE::GE>(selected,token,int32_t(first),active);
        V::Compares<int32_t,CMPMODE::LT>(tmp,token,int32_t(first+words),active);
        V::And(selected,selected,tmp,active); V::And(selected,selected,valid,active);
        V::Adds(offset,token,-int32_t(first),active);
        V::Scatter(window,slot,reinterpret_cast<V::RegTensor<uint32_t>&>(offset),selected);
    }
}

// 4 query × 2 AIV按窗口交错分工，headTile0独写；无需AIC握手或HBM owners。
// 一个Progress最多应用RECORDS_PER_STEP条记录；MTE事件只保护自身输入/写回buffer。
template<bool ResidentInput=false>
class MirrorSimdWindows {
public:
    __aicore__ inline void Init(TPipe* pipe) {
        pipe->InitBuffer(recordsBuf_,kMirrorRecordCache*12);
        pipe->InitBuffer(windowsBuf_,2*kMirrorWindowWords*4);
        pipe->InitBuffer(errorBuf_,256);
        records_=recordsBuf_.Get<int32_t>();
        windows_[0]=windowsBuf_.Get<int32_t>(); windows_[1]=windows_[0][kMirrorWindowWords];
        error_=errorBuf_.Get<float>();
        recordReady_=pipe->AllocEventID<HardEvent::MTE2_V>();
        recordReuse_=pipe->AllocEventID<HardEvent::V_MTE2>();
        vectorDone_=pipe->AllocEventID<HardEvent::V_S>();
        for (uint32_t i=0;i<2;++i) {
            input_[i]=pipe->AllocEventID<HardEvent::MTE2_V>();
            output_[i]=pipe->AllocEventID<HardEvent::V_MTE3>();
            reuse_[i]=pipe->AllocEventID<HardEvent::MTE3_MTE2>();
        }
    }
    __aicore__ inline void Begin(bool enabled,uint32_t query,uint32_t capacity,
        uint32_t slots,__gm__ int32_t* mirror,uint64_t* stats,bool profile) {
        enabled_=enabled; initialized_=false; worked_=false; capacity_=capacity; slots_=slots;
        mirror_.SetGlobalBuffer(mirror); stats_=stats; profile_=profile;
        window_=(query*2+GetSubBlockIdx())*kMirrorWindowWords; bank_=0;
        count_=cursor_=cacheBegin_=cacheCount_=0; recordPending_=recordUsed_=inputPending_=false;
        written_[0]=written_[1]=false;
        if (enabled_ && profile_) stats_[25]=kMirrorSimdMarker;
    }
    __aicore__ inline bool Enabled() const { return enabled_; }
    __aicore__ inline bool Initialized() const { return initialized_; }
    __aicore__ inline bool Active() const { return enabled_ && initialized_ && !Done(); }
    __aicore__ inline void Bind(GlobalTensor<int32_t> source,uint32_t begin,uint32_t end) {
        initialized_=true; source_=source[begin*3]; count_=end-begin;
        if (!count_ || window_>=capacity_) return; // 零miss没有mirror/records DMA或Vector。
        Duplicate(error_,0.0f,64);
        LoadRecords(0); LoadWindow();
    }
    __aicore__ inline void Progress() {
        if (Done()) return;
        const uint64_t start=Clock();
        if (recordPending_) {
            WaitFlag<HardEvent::MTE2_V>(recordReady_); recordPending_=false;
            ValidateMirrorRecords(reinterpret_cast<__ubuf__ int32_t*>(records_.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(error_.GetPhyAddr()),cacheCount_,capacity_,slots_);
            recordUsed_=true;
        }
        if (inputPending_) { WaitFlag<HardEvent::MTE2_V>(input_[bank_]); inputPending_=false; }
        uint32_t n=cacheBegin_+cacheCount_-cursor_;
        if (n>COPY_SFA_MIRROR_RECORDS_PER_STEP) n=COPY_SFA_MIRROR_RECORDS_PER_STEP;
        ApplyMirrorWindow<ResidentInput>(reinterpret_cast<__ubuf__ int32_t*>(windows_[bank_].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(records_[3*(cursor_-cacheBegin_)].GetPhyAddr()),
            n,window_,WindowWords(),capacity_,slots_);
        worked_=true;
        recordUsed_=true; cursor_+=n;
        if (cursor_==count_) {
            SetFlag<HardEvent::V_MTE3>(output_[bank_]);
            WaitFlag<HardEvent::V_MTE3>(output_[bank_]);
            const uint32_t bytes=WindowWords()*4;
            DataCopyExtParams copy{1,bytes,0,0,0};
            DataCopyPad(mirror_[window_],windows_[bank_],copy);
            SetFlag<HardEvent::MTE3_MTE2>(reuse_[bank_]); written_[bank_]=true;
            if (profile_) { ++stats_[26]; stats_[29]+=bytes; }
            window_+=8*kMirrorWindowWords; bank_^=1; cursor_=0;
            if (window_<capacity_) {
                if (cacheBegin_) LoadRecords(0);
                LoadWindow();
            }
        } else if (cursor_==cacheBegin_+cacheCount_) LoadRecords(cursor_);
        if (profile_) stats_[6]+=Clock()-start;
    }
    __aicore__ inline void Finish(uint64_t& error) {
        if (!enabled_ || !initialized_ || !count_) return;
        const uint64_t start=Clock();
        while (!Done()) Progress();
        for (uint32_t i=0;i<2;++i) Release(i);
        if (worked_) {
            // 每个实际处理窗口的lane校验自己的输入；只有一次Vector→Scalar结果读取。
            SetFlag<HardEvent::V_S>(vectorDone_); WaitFlag<HardEvent::V_S>(vectorDone_);
            if (error_.GetValue(0)!=0.0f && !error) error=0x3405;
        }
        if (profile_) stats_[31]+=Clock()-start;
    }
private:
    __aicore__ inline bool Done() const { return !initialized_ || !count_ || window_>=capacity_; }
    __aicore__ inline uint64_t Clock() const { return profile_ ? GetSystemCycle():0; }
    __aicore__ inline uint32_t WindowWords() const {
        const uint32_t left=capacity_-window_; return left<kMirrorWindowWords ? left:kMirrorWindowWords;
    }
    __aicore__ inline void Release(uint32_t bank) {
        if (!written_[bank]) return;
        WaitFlag<HardEvent::MTE3_MTE2>(reuse_[bank]); written_[bank]=false;
    }
    __aicore__ inline void LoadWindow() {
        Release(bank_);
        const uint32_t bytes=WindowWords()*4;
        DataCopyExtParams copy{1,bytes,0,0,0}; DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(windows_[bank_],mirror_[window_],copy,pad);
        SetFlag<HardEvent::MTE2_V>(input_[bank_]); inputPending_=true;
        if (profile_) stats_[28]+=bytes;
    }
    __aicore__ inline void LoadRecords(uint32_t first) {
        if (recordUsed_) {
            SetFlag<HardEvent::V_MTE2>(recordReuse_); WaitFlag<HardEvent::V_MTE2>(recordReuse_);
            recordUsed_=false;
        }
        cacheBegin_=first; cacheCount_=count_-first;
        if (cacheCount_>kMirrorRecordCache) cacheCount_=kMirrorRecordCache;
        DataCopyExtParams copy{1,cacheCount_*12,0,0,0}; DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(records_,source_[first*3],copy,pad);
        SetFlag<HardEvent::MTE2_V>(recordReady_); recordPending_=true;
        if (profile_) { ++stats_[27]; stats_[30]+=cacheCount_*12; }
    }
    TBuf<> recordsBuf_,windowsBuf_,errorBuf_;
    LocalTensor<int32_t> records_,windows_[2]; LocalTensor<float> error_;
    GlobalTensor<int32_t> source_,mirror_;
    TEventID recordReady_,recordReuse_,vectorDone_,input_[2],output_[2],reuse_[2];
    uint64_t* stats_=nullptr;
    uint32_t capacity_=0,slots_=0,window_=0,bank_=0,count_=0,cursor_=0,cacheBegin_=0,cacheCount_=0;
    bool enabled_=false,initialized_=false,profile_=false,recordPending_=false,recordUsed_=false;
    bool inputPending_=false,worked_=false,written_[2]{};
};
} // namespace copy_sfa
